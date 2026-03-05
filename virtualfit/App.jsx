import { useState, useRef, useEffect, useCallback } from "react";

const API = "http://localhost:5000/api";

const SIZE_GUIDE = [
  { label:"XS",   min:0,   max:90   },
  { label:"S",    min:90,  max:110  },
  { label:"M",    min:110, max:135  },
  { label:"L",    min:135, max:160  },
  { label:"XL",   min:160, max:190  },
  { label:"XXL",  min:190, max:220  },
  { label:"XXXL", min:220, max:9999 },
];

// Corner labels and default offsets from body landmarks (normalized -1..1)
// Shirt corners: tl=left-shoulder, tr=right-shoulder, bl=left-hip, br=right-hip
const DEFAULT_SHIRT_OFFSETS = {
  ls: { dx: -0.02, dy: -0.02 },  // left shoulder
  rs: { dx:  0.02, dy: -0.02 },  // right shoulder
  lh: { dx: -0.03, dy:  0.02 },  // left hip
  rh: { dx:  0.03, dy:  0.02 },  // right hip
};
const DEFAULT_PANT_OFFSETS = {
  ls: { dx: -0.02, dy: -0.01 },
  rs: { dx:  0.02, dy: -0.01 },
  lh: { dx: -0.04, dy:  0.03 },
  rh: { dx:  0.04, dy:  0.03 },
};

function Toggle({ checked, onChange, label, color }) {
  return (
    <label className="toggle-wrap" style={{"--accent": color}}>
      <span className="toggle-label">{label}</span>
      <div className={`toggle${checked?" on":""}`} onClick={()=>onChange(!checked)}>
        <div className="toggle-knob"/>
      </div>
    </label>
  );
}

function DropZone({ label, onFile, preview, onClear }) {
  const [drag, setDrag] = useState(false);
  const inp = useRef(null);
  return (
    <div className="dropzone-wrapper">
      <p className="dropzone-label">{label}</p>
      <div
        className={`dropzone${drag?" dragging":""}${preview?" has-preview":""}`}
        onDragOver={e=>{e.preventDefault();setDrag(true);}}
        onDragLeave={()=>setDrag(false)}
        onDrop={e=>{e.preventDefault();setDrag(false);const f=e.dataTransfer.files[0];if(f)onFile(f);}}
        onClick={()=>!preview&&inp.current?.click()}
      >
        {preview ? (
          <>
            <img src={preview} alt="garment" className="dz-preview"/>
            <button className="dz-clear" onClick={e=>{e.stopPropagation();onClear();}}>✕</button>
          </>
        ) : (
          <div className="dz-placeholder">
            <svg width="36" height="36" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
              <path d="M21 15v4a2 2 0 01-2 2H5a2 2 0 01-2-2v-4"/>
              <polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/>
            </svg>
            <span>Drag & drop or <u>browse</u></span>
            <small>PNG · JPG · JPEG</small>
          </div>
        )}
        <input ref={inp} type="file" accept="image/*"
          onChange={e=>{if(e.target.files[0])onFile(e.target.files[0]);}}
          style={{display:"none"}}/>
      </div>
    </div>
  );
}

// Slider row for one corner axis
function CornerSlider({ label, value, onChange, min=-0.15, max=0.15 }) {
  return (
    <div className="corner-row">
      <span className="corner-label">{label}</span>
      <input type="range" min={min} max={max} step={0.005} value={value}
        onChange={e=>onChange(parseFloat(e.target.value))}
        className="corner-slider"/>
      <span className="corner-val">{value>=0?"+":""}{(value*100).toFixed(1)}%</span>
    </div>
  );
}

// 4-corner adjustment panel
function CornerPanel({ title, offsets, onChange, onReset }) {
  const corners = [
    { key:"ls", label:"↖ Left Shoulder" },
    { key:"rs", label:"↗ Right Shoulder" },
    { key:"lh", label:"↙ Left Hip" },
    { key:"rh", label:"↘ Right Hip" },
  ];
  return (
    <div className="corner-panel">
      <div className="corner-panel-header">
        <span>{title} Corners</span>
        <button className="reset-btn" onClick={onReset}>↺ Reset</button>
      </div>
      {corners.map(({key,label})=>(
        <div key={key} className="corner-group">
          <p className="corner-group-label">{label}</p>
          <CornerSlider label="X" value={offsets[key].dx}
            onChange={v=>onChange(key,"dx",v)}/>
          <CornerSlider label="Y" value={offsets[key].dy}
            onChange={v=>onChange(key,"dy",v)}/>
        </div>
      ))}
    </div>
  );
}

export default function App() {
  const [shirtPreview, setShirtPreview] = useState(null);
  const [shirtBgRm,    setShirtBgRm]   = useState(null);
  const [pantPreview,  setPantPreview]  = useState(null);
  const [pantBgRm,     setPantBgRm]    = useState(null);

  const [showShirt,  setShowShirt]  = useState(true);
  const [showPant,   setShowPant]   = useState(false);
  const [showCorners,setShowCorners]= useState(false);
  const [activeTab,  setActiveTab]  = useState("shirt"); // "shirt"|"pant"

  const [shirtOffsets, setShirtOffsets] = useState(JSON.parse(JSON.stringify(DEFAULT_SHIRT_OFFSETS)));
  const [pantOffsets,  setPantOffsets]  = useState(JSON.parse(JSON.stringify(DEFAULT_PANT_OFFSETS)));

  const videoRef    = useRef(null);
  const canvasRef   = useRef(null);
  const intervalRef = useRef(null);
  const busyRef     = useRef(false);
  const offsetsRef  = useRef({ shirt: shirtOffsets, pant: pantOffsets });

  const [streaming,    setStreaming]    = useState(false);
  const [measurements, setMeasurements] = useState(null);
  const [bgStatus,     setBgStatus]    = useState({});
  const [backendOk,    setBackendOk]   = useState(null);

  const W = 640, H = 480;

  // Keep ref in sync
  useEffect(()=>{ offsetsRef.current = { shirt:shirtOffsets, pant:pantOffsets }; },
    [shirtOffsets, pantOffsets]);

  useEffect(()=>{
    fetch(`${API}/health`).then(r=>r.json()).then(d=>setBackendOk(d)).catch(()=>setBackendOk(false));
  },[]);

  const fileToUrl = f => new Promise(res=>{const r=new FileReader();r.onload=e=>res(e.target.result);r.readAsDataURL(f);});

  const removeBg = async (url, type) => {
    setBgStatus(s=>({...s,[type]:"loading"}));
    try {
      const r = await fetch(`${API}/remove-bg`,{
        method:"POST", headers:{"Content-Type":"application/json"},
        body:JSON.stringify({image:url, type})
      });
      const j = await r.json();
      if(j.image){ setBgStatus(s=>({...s,[type]:"done"})); return j.image; }
    } catch(_){}
    setBgStatus(s=>({...s,[type]:"error"}));
    return url;
  };

  const handleShirt = async f => {
    const url = await fileToUrl(f); setShirtPreview(url);
    const bg  = await removeBg(url,"shirt"); setShirtBgRm(bg);
  };
  const handlePant = async f => {
    const url = await fileToUrl(f); setPantPreview(url);
    const bg  = await removeBg(url,"pant"); setPantBgRm(bg);
  };

  const updateOffset = (type, corner, axis, val) => {
    if (type==="shirt") setShirtOffsets(s=>({...s,[corner]:{...s[corner],[axis]:val}}));
    else                setPantOffsets(s=>({...s,[corner]:{...s[corner],[axis]:val}}));
  };

  const detectAndDraw = useCallback(async () => {
    const video  = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || video.readyState < 2 || !canvas || busyRef.current) return;

    const garments = [];
    if (showShirt) garments.push("shirt");
    if (showPant)  garments.push("pant");

    // Mirror snapshot
    const snap = document.createElement("canvas");
    snap.width = W; snap.height = H;
    const sc = snap.getContext("2d");
    sc.translate(W,0); sc.scale(-1,1);
    sc.drawImage(video,0,0,W,H);
    const dataUrl = snap.toDataURL("image/jpeg",0.72);

    if (!garments.length) {
      canvas.getContext("2d").drawImage(snap,0,0);
      return;
    }

    busyRef.current = true;
    try {
      const r = await fetch(`${API}/pose`,{
        method:"POST", headers:{"Content-Type":"application/json"},
        body:JSON.stringify({
          image: dataUrl,
          garments,
          shirt_offsets: offsetsRef.current.shirt,
          pant_offsets:  offsetsRef.current.pant,
        })
      });
      const j = await r.json();
      if (j.frame) {
        const img = new Image();
        img.onload = () => { canvas.getContext("2d").clearRect(0,0,W,H); canvas.getContext("2d").drawImage(img,0,0,W,H); };
        img.src = j.frame;
      } else {
        canvas.getContext("2d").drawImage(snap,0,0);
      }
      if (j.measurements) setMeasurements(j.measurements);
    } catch(_){
      canvas.getContext("2d").drawImage(snap,0,0);
    } finally { busyRef.current = false; }
  }, [showShirt, showPant]);

  useEffect(()=>{
    if (streaming) intervalRef.current = setInterval(detectAndDraw, 200);
    else clearInterval(intervalRef.current);
    return ()=>clearInterval(intervalRef.current);
  }, [streaming, detectAndDraw]);

  const startCam = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({video:{width:W,height:H}});
      videoRef.current.srcObject = stream;
      await videoRef.current.play();
      setStreaming(true);
    } catch(e){ alert("Camera error: "+e.message); }
  };
  const stopCam = () => {
    videoRef.current?.srcObject?.getTracks().forEach(t=>t.stop());
    if(videoRef.current) videoRef.current.srcObject=null;
    clearInterval(intervalRef.current);
    setStreaming(false); setMeasurements(null);
  };

  return (
    <div className="app">
      <header className="header">
        <div className="header-inner">
          <div className="logo">
            <span className="logo-icon">👕</span>
            <span className="logo-text">VirtualFit</span>
            <span className="logo-sub">AI Try-On</span>
          </div>
          <div style={{display:"flex",gap:12,alignItems:"center"}}>
            <button className={`corner-toggle-btn${showCorners?" active":""}`}
              onClick={()=>setShowCorners(s=>!s)}>
              ⊹ Adjust Corners
            </button>
            <div className="backend-badge" data-ok={backendOk?"true":"false"}>
              {backendOk===null?"⏳ Connecting…"
                :backendOk===false?"⚠️ Backend offline"
                :`✅ Live${backendOk.mediapipe?" · MediaPipe":""}${backendOk.rembg?" · rembg":""}`}
            </div>
          </div>
        </div>
      </header>

      <div className="layout">
        {/* LEFT */}
        <aside className="panel-left">
          <h2 className="section-title">Garments</h2>
          <div className="toggles-row">
            <Toggle checked={showShirt} onChange={setShowShirt} label="Shirt" color="#6ee7f7"/>
            <Toggle checked={showPant}  onChange={setShowPant}  label="Pant"  color="#b4a4ff"/>
          </div>

          {showShirt && (
            <DropZone label="Upload Shirt" onFile={handleShirt} preview={shirtPreview}
              onClear={()=>{setShirtPreview(null);setShirtBgRm(null);}}/>
          )}
          {bgStatus.shirt==="loading" && <p className="status loading">🔄 Removing background…</p>}
          {bgStatus.shirt==="done" && shirtBgRm && (
            <div className="bg-removed-preview">
              <p className="status done">✅ Ready for try-on!</p>
              <img src={shirtBgRm} alt="shirt no bg"/>
            </div>
          )}

          {showPant && (
            <DropZone label="Upload Pant" onFile={handlePant} preview={pantPreview}
              onClear={()=>{setPantPreview(null);setPantBgRm(null);}}/>
          )}
          {bgStatus.pant==="loading" && <p className="status loading">🔄 Removing background…</p>}
          {bgStatus.pant==="done" && pantBgRm && (
            <div className="bg-removed-preview">
              <p className="status done">✅ Ready for try-on!</p>
              <img src={pantBgRm} alt="pant no bg"/>
            </div>
          )}

          <div className="size-guide">
            <h3>Size Guide (Shoulder Width)</h3>
            <ul>
              {SIZE_GUIDE.map(s=>(
                <li key={s.label} className={measurements?.size===s.label?"active":""}>
                  <strong>{s.label}</strong>
                  <span>{s.min}–{s.max===9999?"∞":s.max} px</span>
                </li>
              ))}
            </ul>
            {measurements?.size && (
              <div className="detected-size">
                Detected: <strong>{measurements.size}</strong>
                {measurements.shoulder_px && <span> ({measurements.shoulder_px}px)</span>}
              </div>
            )}
          </div>
        </aside>

        {/* CENTER */}
        <main className="panel-center">
          <div className="cam-wrapper" style={{width:W,height:H}}>
            <video ref={videoRef} width={W} height={H} playsInline muted style={{display:"none"}}/>
            <canvas ref={canvasRef} width={W} height={H} className="cam-canvas"/>
            {!streaming && (
              <div className="cam-placeholder">
                <div className="cam-icon">📷</div>
                <p>Start camera to begin try-on</p>
                <small>Upload shirt · Stand 1.5–2m away · Show full torso</small>
              </div>
            )}
          </div>
          <div className="cam-controls">
            {!streaming
              ? <button className="btn btn-primary" onClick={startCam}>▶ Start Camera</button>
              : <button className="btn btn-danger"  onClick={stopCam}>⏹ Stop Camera</button>
            }
          </div>
          {streaming && (
            <div className="pose-hints">
              💡 Use <strong>Adjust Corners</strong> to fine-tune fit at each body point
            </div>
          )}
        </main>

        {/* RIGHT — Corner controls OR detection */}
        <aside className="panel-right">
          {showCorners ? (
            <>
              <h2 className="section-title">Corner Adjust</h2>
              <div className="tab-row">
                <button className={`tab-btn${activeTab==="shirt"?" active":""}`} onClick={()=>setActiveTab("shirt")}>Shirt</button>
                <button className={`tab-btn${activeTab==="pant"?" active":""}`}  onClick={()=>setActiveTab("pant")}>Pant</button>
              </div>
              {activeTab==="shirt" ? (
                <CornerPanel title="Shirt"
                  offsets={shirtOffsets}
                  onChange={(corner,axis,val)=>updateOffset("shirt",corner,axis,val)}
                  onReset={()=>setShirtOffsets(JSON.parse(JSON.stringify(DEFAULT_SHIRT_OFFSETS)))}/>
              ) : (
                <CornerPanel title="Pant"
                  offsets={pantOffsets}
                  onChange={(corner,axis,val)=>updateOffset("pant",corner,axis,val)}
                  onReset={()=>setPantOffsets(JSON.parse(JSON.stringify(DEFAULT_PANT_OFFSETS)))}/>
              )}
            </>
          ) : (
            <>
              <h2 className="section-title">Detection</h2>
              <div className="info-card">
                <h4>Shoulder Width</h4>
                <div className="metric">{measurements?.shoulder_px?`${measurements.shoulder_px}px`:"—"}</div>
              </div>
              <div className="info-card">
                <h4>Recommended Size</h4>
                <div className="metric size">{measurements?.size??"—"}</div>
              </div>
              {measurements?.torso_px && (
                <div className="info-card">
                  <h4>Torso Height</h4>
                  <div className="metric" style={{fontSize:"22px"}}>{measurements.torso_px}px</div>
                </div>
              )}
              <div className="info-card tech-stack">
                <h4>Tech Stack</h4>
                <ul>
                  <li>🧠 MediaPipe Pose</li>
                  <li>📐 Perspective Warp</li>
                  <li>⊹ Corner Adjustment</li>
                  <li>✂️ rembg U2-Net</li>
                  <li>📷 OpenCV</li>
                  <li>⚛️ React + Canvas</li>
                </ul>
              </div>
            </>
          )}
        </aside>
      </div>
    </div>
  );
}
