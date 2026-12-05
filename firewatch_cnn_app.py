import json
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "cnn_output" / "best_cnn.pth"
RESULTS_PATH = ROOT / "cnn_output" / "test_results.json"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
FALLBACK_CLASSES = ["fire", "fire_smoke", "normal", "smoke"]
IMAGE_SIZE = 224

st.set_page_config(page_title="FireWatch CNN Dashboard", page_icon="🔥", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');
.stApp{background:radial-gradient(circle at 10% 0%,#183653 0,transparent 30%),radial-gradient(circle at 90% 5%,#512f35 0,transparent 25%),linear-gradient(135deg,#0a1020,#111b30 60%,#17172b);color:#edf3ff;font-family:'DM Sans',sans-serif}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#111b30,#17172b);border-right:1px solid #30415c}
.block-container{max-width:1450px;padding-top:1.5rem}
h1,h2,h3{font-family:'Space Grotesk',sans-serif!important;color:#f5f8ff}
.hero{padding:1.6rem 1.8rem;border-radius:22px;background:linear-gradient(110deg,#1b3b59,#202c49 60%,#50343a);border:1px solid #49617d;box-shadow:0 16px 45px #0005;margin-bottom:1.2rem}
.kicker{color:#70e2ec;font-size:.78rem;font-weight:800;letter-spacing:.16em;text-transform:uppercase}
.hero-title{font-family:'Space Grotesk',sans-serif;font-size:clamp(2rem,4vw,3rem);font-weight:700;color:white;margin:.2rem 0}
.hero-sub{color:#c6d5e9;margin:0}
.pill{display:inline-block;padding:.3rem .7rem;border-radius:99px;background:#48d7e822;border:1px solid #48d7e866;color:#9af3f5;font-size:.78rem;font-weight:700;margin:.5rem .3rem 0 0}
.metric{background:linear-gradient(145deg,#1d2c48,#172238);border:1px solid #49617d66;border-radius:16px;padding:1rem 1.1rem;min-height:105px}
.metric-label{color:#aebdd3;font-size:.76rem;font-weight:700;text-transform:uppercase}
.metric-value{color:#fff;font-size:1.8rem;font-weight:700;margin-top:.2rem}
.metric-note{color:#91a5c3;font-size:.75rem}
.status{padding:.9rem 1.1rem;border-radius:13px;font-weight:800;margin:.6rem 0 1rem}
.fire{background:#ff5d6c22;color:#ffabb2;border:1px solid #ff5d6c88}
.smoke{background:#ff9b5422;color:#ffc18f;border:1px solid #ff9b5488}
.normal{background:#42d39222;color:#91e9be;border:1px solid #42d39277}
div.stButton>button,div.stDownloadButton>button{border-radius:10px;background:linear-gradient(100deg,#147d9b,#2866a4);border:1px solid #48d7e877;color:white;font-weight:700}
</style>
""", unsafe_allow_html=True)

def metric_card(label, value, note=""):
    st.markdown(f'<div class="metric"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>', unsafe_allow_html=True)

@st.cache_resource(show_spinner="Loading FireWatch ResNet18 CNN...")
def load_classifier(path, device_name):
    ckpt = torch.load(path, map_location=device_name, weights_only=True)
    names = ckpt.get("class_names", FALLBACK_CLASSES)
    size = ckpt.get("image_size", IMAGE_SIZE)
    net = models.resnet18(weights=None)
    net.fc = nn.Linear(net.fc.in_features, len(names))
    net.load_state_dict(ckpt["model_state_dict"])
    net.to(device_name).eval()
    return net, names, size

def predict(net, names, size, image):
    tfm = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    x = tfm(image.convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.inference_mode():
        probs = torch.softmax(net(x), dim=1)[0].cpu().numpy()
    order = np.argsort(probs)[::-1]
    return names[int(order[0])], float(probs[order[0]]), {names[int(i)]: float(probs[i]) for i in order}

def show_status(label, confidence):
    if label in ("fire", "fire_smoke"):
        css, msg = "fire", "🔥 FIRE CLASSIFIED — investigate immediately"
    elif label == "smoke":
        css, msg = "smoke", "⚠️ SMOKE CLASSIFIED — investigate the area"
    else:
        css, msg = "normal", "✓ CLASSIFIED AS NORMAL"
    st.markdown(f'<div class="status {css}">{msg}<span style="float:right">{confidence*100:.1f}% confidence</span></div>', unsafe_allow_html=True)

def add_event(source, filename, label, confidence, ms):
    st.session_state.events.insert(0, {
        "Time": time.strftime("%Y-%m-%d %H:%M:%S"), "Source": source,
        "File": filename, "Prediction": label.replace("_"," ").title(),
        "Confidence": f"{confidence*100:.1f}%", "Inference (ms)": round(ms,1)
    })

if "events" not in st.session_state:
    st.session_state.events = []

with st.sidebar:
    st.markdown("## 🔥 FireWatch")
    st.caption("CNN-powered fire & smoke classification")
    page = st.radio("DASHBOARD", ["Overview","Image analysis","Video analysis","Webcam snapshot","Model evaluation","Incident history"])
    st.markdown("---")
    st.caption(f"Compute: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    st.caption("Model: cnn_output/best_cnn.pth")
    st.caption("Classes: Fire · Fire + Smoke · Normal · Smoke")
    st.caption("AI assistance only. Verify alerts and follow emergency procedures.")

st.markdown("""
<div class="hero">
<div class="kicker">Computer vision · Deep learning · Safety monitoring</div>
<div class="hero-title">🔥 FireWatch Dashboard</div>
<p class="hero-sub">CNN-based image classification for fire and smoke monitoring.</p>
<span class="pill">ResNet18 CNN</span><span class="pill">4 image classes</span><span class="pill">GPU supported</span>
</div>
""", unsafe_allow_html=True)

net = names = size = None
if page in ["Image analysis","Video analysis","Webcam snapshot"]:
    if not MODEL_PATH.exists():
        st.error(f"Model not found: {MODEL_PATH}")
        st.info("Keep cnn_output/best_cnn.pth inside your DEL-AAT folder.")
        st.stop()
    try:
        net, names, size = load_classifier(str(MODEL_PATH), str(DEVICE))
    except Exception as exc:
        st.error(f"Could not load CNN: {exc}")
        st.stop()

if page == "Overview":
    st.subheader("Project overview")
    cols = st.columns(4)
    for c,l,v,n in zip(cols,["Model","Test accuracy","Test images","Classes"],["ResNet18 CNN","91.64%","4,306","04"],["Transfer learning","Held-out test result","D-Fire test split","Fire, fire + smoke, normal, smoke"]):
        with c: metric_card(l,v,n)
    a,b = st.columns(2)
    with a:
        st.markdown("### Welcome to FireWatch")
        st.write("Upload an image, video or webcam snapshot to classify it as Fire, Fire + Smoke, Normal or Smoke.")
        st.write("Image analysis · Sampled video analysis · Webcam snapshot · Model evaluation")
    with b:
        st.markdown("### Model snapshot")
        st.write("Test accuracy: **91.64%**")
        st.write("Macro precision: **87.68%**")
        st.write("Macro recall: **88.98%**")
        st.write("Macro F1-score: **88.30%**")
    st.info("Metrics measure image classification against image-level labels derived from D-Fire annotations. This CNN does not draw object-detection boxes.")

elif page == "Image analysis":
    st.subheader("🖼️ Image classification")
    uploaded = st.file_uploader("Upload an image", type=["jpg","jpeg","png","bmp","webp"])
    if uploaded:
        try:
            image = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
            t0 = time.perf_counter()
            label, conf, probs = predict(net,names,size,image)
            ms = (time.perf_counter()-t0)*1000
            show_status(label,conf)
            left,right = st.columns(2)
            with left:
                st.markdown("#### Uploaded image")
                st.image(image,use_container_width=True)
            with right:
                st.markdown("#### Class probabilities")
                st.bar_chart({k.replace("_"," ").title():v for k,v in probs.items()})
                st.caption(f"Inference time: {ms:.1f} ms")
            st.dataframe([{"Class":k.replace("_"," ").title(),"Probability":f"{v*100:.2f}%"} for k,v in probs.items()],use_container_width=True,hide_index=True)
            key=(uploaded.name,uploaded.size)
            if st.session_state.get("last_image_key") != key:
                st.session_state.last_image_key=key
                add_event("Image",uploaded.name,label,conf,ms)
        except Exception as exc:
            st.error(f"Image classification failed: {exc}")

elif page == "Video analysis":
    st.subheader("🎞️ Video classification")
    st.caption("The CNN classifies sampled frames; it does not track objects.")
    uploaded=st.file_uploader("Upload a video",type=["mp4","avi","mov","mkv"])
    interval=st.slider("Analyse every Nth frame",1,30,10)
    if uploaded and st.button("▶ Analyse video",type="primary"):
        suffix=Path(uploaded.name).suffix or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False,suffix=suffix) as tmp:
            tmp.write(uploaded.getvalue()); video_path=tmp.name
        cap=cv2.VideoCapture(video_path)
        if not cap.isOpened():
            st.error("Could not open video. Try MP4 format.")
        else:
            total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
            fps=cap.get(cv2.CAP_PROP_FPS) or 25.0
            progress=st.progress(0.0); preview=st.empty(); rows=[]; idx=0
            try:
                while True:
                    ok,frame=cap.read()
                    if not ok: break
                    idx+=1
                    if idx % interval: continue
                    pil=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
                    t0=time.perf_counter()
                    label,conf,_=predict(net,names,size,pil)
                    ms=(time.perf_counter()-t0)*1000
                    rows.append({"Frame":idx,"Time (seconds)":round(idx/fps,2),"Prediction":label.replace("_"," ").title(),"Confidence":f"{conf*100:.1f}%","Inference (ms)":round(ms,1)})
                    preview.image(pil,caption=f"Frame {idx}: {label.replace('_',' ').title()} ({conf*100:.1f}%)",use_container_width=True)
                    progress.progress(min(idx/total,1.0))
            finally:
                cap.release(); Path(video_path).unlink(missing_ok=True)
            if rows:
                st.success(f"Analysed {len(rows)} sampled frames.")
                st.dataframe(rows,use_container_width=True,hide_index=True)
                st.download_button("⬇️ Download frame results CSV",pd.DataFrame(rows).to_csv(index=False).encode("utf-8"),"firewatch_video_predictions.csv","text/csv")
            else: st.warning("No frames were sampled. Try a smaller interval.")

elif page == "Webcam snapshot":
    st.subheader("📷 Webcam snapshot classification")
    shot=st.camera_input("Take a picture using your camera")
    if shot:
        image=Image.open(shot).convert("RGB")
        t0=time.perf_counter(); label,conf,probs=predict(net,names,size,image); ms=(time.perf_counter()-t0)*1000
        show_status(label,conf); st.image(image,use_container_width=True)
        st.dataframe([{"Class":k.replace("_"," ").title(),"Probability":f"{v*100:.2f}%"} for k,v in probs.items()],use_container_width=True,hide_index=True)
        if st.button("Save webcam result to incident history"):
            add_event("Webcam","camera snapshot",label,conf,ms); st.success("Saved to session history.")

elif page == "Model evaluation":
    st.subheader("📊 CNN model evaluation")
    if RESULTS_PATH.exists():
        data=json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
        cols=st.columns(4)
        for c,l,k in zip(cols,["Test accuracy","Macro precision","Macro recall","Macro F1-score"],["test_accuracy","precision","recall","macro_f1"]):
            with c: metric_card(l,f"{data[k]*100:.2f}%","Held-out test set")
        st.markdown("### Confusion matrix")
        matrix=data.get("confusion_matrix",[])
        labels=data.get("class_names",FALLBACK_CLASSES)
        if matrix:
            st.dataframe(pd.DataFrame(matrix,index=labels,columns=labels),use_container_width=True)
            st.caption("Rows = actual classes; columns = predicted classes.")
    else:
        st.warning("cnn_output/test_results.json was not found.")

elif page == "Incident history":
    st.subheader("🧾 Incident history")
    if st.session_state.events:
        df=pd.DataFrame(st.session_state.events)
        st.dataframe(df,use_container_width=True,hide_index=True)
        st.download_button("⬇️ Download history CSV",df.to_csv(index=False).encode("utf-8"),"firewatch_incident_history.csv","text/csv")
        if st.button("Clear history"): st.session_state.events=[]; st.rerun()
    else:
        st.info("No events logged in this session yet. Analyse an image, video or webcam snapshot.")

st.markdown("---")
st.markdown('<div style="text-align:center;color:#91a5c3;font-size:.82rem">🔥 FireWatch · ResNet18 CNN Classification · AI-assisted monitoring</div>',unsafe_allow_html=True)
