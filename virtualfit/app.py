import os
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import io, base64, threading, time, math
import cv2
import numpy as np
from PIL import Image
from flask import Flask, request, jsonify, Response
from flask_cors import CORS

MP_AVAILABLE = False
mp_pose = None
mp_drawing = None
try:
    import mediapipe as mp
    mp_pose    = mp.solutions.pose
    mp_drawing = mp.solutions.drawing_utils
    MP_AVAILABLE = True
    print("✅  MediaPipe loaded")
except Exception as e:
    print(f"⚠  MediaPipe: {e}")

REMBG_AVAILABLE = False
try:
    from rembg import remove as rembg_remove
    REMBG_AVAILABLE = True
    print("✅  rembg loaded")
except Exception as e:
    print(f"⚠  rembg: {e}")

app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": "*"}})
os.makedirs("uploads", exist_ok=True)

cam_lock     = threading.Lock()
latest_frame = None
cam_running  = False
_pose_inst   = None
_cloth_store = {}

def get_pose():
    global _pose_inst
    if _pose_inst is None and MP_AVAILABLE:
        _pose_inst = mp_pose.Pose(
            static_image_mode=False, model_complexity=2,
            smooth_landmarks=True,
            min_detection_confidence=0.6, min_tracking_confidence=0.6)
    return _pose_inst

def pil_to_b64(img, fmt="PNG"):
    buf = io.BytesIO(); img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode()

def b64_to_cv2(s):
    data = base64.b64decode(s.split(",")[-1])
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)

def b64_to_pil(s):
    data = base64.b64decode(s.split(",")[-1])
    return Image.open(io.BytesIO(data)).convert("RGBA")

def remove_background(pil_img):
    if REMBG_AVAILABLE:
        buf = io.BytesIO(); pil_img.save(buf, format="PNG")
        return Image.open(io.BytesIO(rembg_remove(buf.getvalue()))).convert("RGBA")
    img  = pil_img.convert("RGBA"); data = np.array(img)
    mask = (data[:,:,0]>230)&(data[:,:,1]>230)&(data[:,:,2]>230)
    data[mask,3]=0
    return Image.fromarray(data)

def get_cloth_keypoints(cloth_bgra):
    """Find actual cloth bounding corners from alpha mask."""
    alpha = cloth_bgra[:,:,3] if cloth_bgra.shape[2]==4 \
            else cv2.cvtColor(cloth_bgra, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(alpha, 10, 255, cv2.THRESH_BINARY)
    # Morphological close to fill holes
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT,(15,15))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    ch, cw = cloth_bgra.shape[:2]
    if not contours:
        return {
            'tl':(int(cw*0.1), 0),
            'tr':(int(cw*0.9), 0),
            'bl':(int(cw*0.05), ch),
            'br':(int(cw*0.95), ch),
        }
    x,y,w,h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    # Shirt: top corners = shoulder line, bottom corners = hem
    return {
        'tl': (x + int(w*0.08),  y),          # top-left  (left shoulder)
        'tr': (x + int(w*0.92),  y),           # top-right (right shoulder)
        'bl': (x + int(w*0.05),  y+h),         # bottom-left  (left hem)
        'br': (x + int(w*0.95),  y+h),         # bottom-right (right hem)
    }

def warp_cloth(cloth_bgra, dst_tl, dst_tr, dst_bl, dst_br, frame_shape):
    """4-point perspective warp from cloth corners to body destination points."""
    fh, fw = frame_shape[:2]
    ckp  = get_cloth_keypoints(cloth_bgra)
    src  = np.float32([ckp['tl'], ckp['tr'], ckp['bl'], ckp['br']])
    dst  = np.float32([dst_tl,   dst_tr,    dst_bl,    dst_br   ])
    M    = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(cloth_bgra, M, (fw, fh),
                               flags=cv2.INTER_LANCZOS4,
                               borderMode=cv2.BORDER_CONSTANT,
                               borderValue=(0,0,0,0))

def blend(frame, warped):
    if warped.shape[2] == 4:
        a = warped[:,:,3:4].astype(float) / 255.0
        return (a * warped[:,:,:3] + (1-a) * frame).astype(np.uint8)
    return frame

def estimate_size(sw):
    for s,e,l in [(0,90,"XS"),(90,110,"S"),(110,135,"M"),(135,160,"L"),(160,190,"XL"),(190,220,"XXL")]:
        if sw < e: return l
    return "XXXL"

def apply_offsets(pt, off, W, H):
    return (int(pt[0] + off.get("dx",0)*W), int(pt[1] + off.get("dy",0)*H))

def process_frame(frame_bgr, garments, shirt_offsets=None, pant_offsets=None):
    pose = get_pose()
    if pose is None:
        return frame_bgr, {}

    H, W = frame_bgr.shape[:2]
    res  = pose.process(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    if not res.pose_landmarks:
        return frame_bgr, {}

    lm = res.pose_landmarks.landmark
    def px(i): return (int(lm[i].x*W), int(lm[i].y*H))

    # ── Key body landmarks ──────────────────────────────────────
    l_shoulder = px(11);  r_shoulder = px(12)
    l_hip      = px(23);  r_hip      = px(24)
    l_ankle    = px(27);  r_ankle    = px(28)
    l_elbow    = px(13);  r_elbow    = px(14)

    # Shoulder width & torso metrics
    sw   = math.dist(l_shoulder, r_shoulder)
    th   = math.dist(
        ((l_shoulder[0]+r_shoulder[0])//2, (l_shoulder[1]+r_shoulder[1])//2),
        ((l_hip[0]+r_hip[0])//2,           (l_hip[1]+r_hip[1])//2))
    size = estimate_size(sw)
    out  = frame_bgr.copy()

    so = shirt_offsets or {}
    po = pant_offsets  or {}

    # ════════════════════════════════════════════════════════════
    #  SHIRT — warp from shoulders (top) to hips (bottom)
    #  We extend OUTWARD so sleeve sides cover arm regions
    # ════════════════════════════════════════════════════════════
    if "shirt" in garments and _cloth_store.get("shirt") is not None:

        # Shoulder spread: push outward past shoulder landmarks
        spread = sw * 0.18   # how much to extend past each shoulder

        # Top corners sit AT the shoulder joint level (not below)
        tl = (int(l_shoulder[0] - spread), int(l_shoulder[1] - th*0.04))
        tr = (int(r_shoulder[0] + spread), int(r_shoulder[1] - th*0.04))

        # Bottom corners: extend outward at hip level for natural drape
        hip_spread = sw * 0.12
        bl = (int(l_hip[0] - hip_spread), int(l_hip[1] + th*0.08))
        br = (int(r_hip[0] + hip_spread), int(r_hip[1] + th*0.08))

        # Apply user corner offsets
        tl = apply_offsets(tl, so.get("ls",{}), W, H)
        tr = apply_offsets(tr, so.get("rs",{}), W, H)
        bl = apply_offsets(bl, so.get("lh",{}), W, H)
        br = apply_offsets(br, so.get("rh",{}), W, H)

        warped = warp_cloth(_cloth_store["shirt"], tl, tr, bl, br, frame_bgr.shape)
        out    = blend(out, warped)

        # Corner dots (cyan)
        for pt in [tl,tr,bl,br]:
            cv2.circle(out, pt, 6, (110,231,247), -1)
            cv2.circle(out, pt, 8, (255,255,255), 1)

    # ════════════════════════════════════════════════════════════
    #  PANT — warp from hip waistband (top) to ankles (bottom)
    #  Top edge sits snug just above hip landmark
    # ════════════════════════════════════════════════════════════
    if "pant" in garments and _cloth_store.get("pant") is not None:

        hip_w     = math.dist(l_hip, r_hip)
        waist_pad = hip_w * 0.14   # extend outward from hip points

        # Waistband sits ABOVE the hip landmark
        waist_rise = th * 0.08
        tl = (int(l_hip[0] - waist_pad), int(l_hip[1] - waist_rise))
        tr = (int(r_hip[0] + waist_pad), int(r_hip[1] - waist_rise))

        # Ankle: extend slightly outward
        ankle_pad = hip_w * 0.08
        bl = (int(l_ankle[0] - ankle_pad), int(l_ankle[1]))
        br = (int(r_ankle[0] + ankle_pad), int(r_ankle[1]))

        # Apply user offsets
        tl = apply_offsets(tl, po.get("ls",{}), W, H)
        tr = apply_offsets(tr, po.get("rs",{}), W, H)
        bl = apply_offsets(bl, po.get("lh",{}), W, H)
        br = apply_offsets(br, po.get("rh",{}), W, H)

        warped = warp_cloth(_cloth_store["pant"], tl, tr, bl, br, frame_bgr.shape)
        out    = blend(out, warped)

        # Corner dots (violet)
        for pt in [tl,tr,bl,br]:
            cv2.circle(out, pt, 6, (180,164,255), -1)
            cv2.circle(out, pt, 8, (255,255,255), 1)

    cv2.putText(out, f"Shoulder:{int(sw)}px  Size:{size}",
                (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0,255,120), 2)

    return out, {'shoulder_px':int(sw),'torso_px':int(th),'size':size}


@app.route("/api/health")
def health():
    return jsonify({"status":"ok","mediapipe":MP_AVAILABLE,"rembg":REMBG_AVAILABLE})

@app.route("/api/remove-bg", methods=["POST"])
def remove_bg():
    data = request.json
    if not data or "image" not in data: return jsonify({"error":"No image"}),400
    try:
        gtype  = data.get("type","shirt")
        result = remove_background(b64_to_pil(data["image"]).convert("RGB"))
        _cloth_store[gtype] = cv2.cvtColor(np.array(result), cv2.COLOR_RGBA2BGRA)
        print(f"✅ Stored {gtype}: {_cloth_store[gtype].shape}")
        return jsonify({"image":"data:image/png;base64,"+pil_to_b64(result)})
    except Exception as e: return jsonify({"error":str(e)}),500

@app.route("/api/pose", methods=["POST"])
def detect_pose():
    data = request.json
    if not data or "image" not in data: return jsonify({"error":"No image"}),400
    try:
        frame         = b64_to_cv2(data["image"])
        garments      = data.get("garments",["shirt"])
        shirt_offsets = data.get("shirt_offsets")
        pant_offsets  = data.get("pant_offsets")
        result_frame, measurements = process_frame(frame, garments, shirt_offsets, pant_offsets)
        _, jpg = cv2.imencode(".jpg", result_frame, [cv2.IMWRITE_JPEG_QUALITY,85])
        b64 = "data:image/jpeg;base64,"+base64.b64encode(jpg.tobytes()).decode()
        return jsonify({"frame":b64,"measurements":measurements})
    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({"error":str(e)}),500

def _cam_worker(garments):
    global latest_frame, cam_running
    cap = cv2.VideoCapture(0)
    if not cap.isOpened(): cam_running=False; return
    while cam_running:
        ret, frame = cap.read()
        if not ret: time.sleep(0.05); continue
        result_frame,_ = process_frame(frame, garments)
        _,jpg = cv2.imencode(".jpg",result_frame,[cv2.IMWRITE_JPEG_QUALITY,75])
        with cam_lock: latest_frame=jpg.tobytes()
        time.sleep(0.033)
    cap.release()

@app.route("/api/stream/start", methods=["POST"])
def stream_start():
    global cam_running
    if cam_running: return jsonify({"status":"already running"})
    garments=request.json.get("garments",["shirt"]) if request.json else ["shirt"]
    cam_running=True
    threading.Thread(target=_cam_worker,args=(garments,),daemon=True).start()
    return jsonify({"status":"started"})

@app.route("/api/stream/stop", methods=["POST"])
def stream_stop():
    global cam_running; cam_running=False
    return jsonify({"status":"stopped"})

@app.route("/api/stream/feed")
def stream_feed():
    def gen():
        while True:
            with cam_lock: frame=latest_frame
            if frame: yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"+frame+b"\r\n"
            time.sleep(0.033)
    return Response(gen(),mimetype="multipart/x-mixed-replace; boundary=frame")

if __name__=="__main__":
    print("🚀  Virtual Try-On backend on http://localhost:5000")
    print(f"   MediaPipe : {'✅' if MP_AVAILABLE else '❌'}")
    print(f"   rembg     : {'✅' if REMBG_AVAILABLE else '❌'}")
    app.run(host="0.0.0.0",port=5000,debug=False,threaded=True)
