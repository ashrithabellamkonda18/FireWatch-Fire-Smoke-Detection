"""FireWatch colourful Streamlit dashboard."""
import json
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageOps

from utils.detector import detect, load_model, summarize
from utils.history import new_entry, to_dataframe

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "best_yolov8s.pt"
OUTPUTS = ROOT / "outputs"
OUTPUTS.mkdir(exist_ok=True)

st.set_page_config(page_title="FireWatch Dashboard", page_icon="🔥", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');
.stApp {
 background: radial-gradient(circle at 10% 0%,#183653 0,transparent 30%),
             radial-gradient(circle at 90% 5%,#512f35 0,transparent 25%),
             linear-gradient(135deg,#0a1020,#111b30 60%,#17172b);
 color:#edf3ff; font-family:'DM Sans',sans-serif;
}
[data-testid="stSidebar"] {background:linear-gradient(180deg,#111b30,#17172b);border-right:1px solid #30415c;}
.block-container{max-width:1450px;padding-top:1.5rem;}
h1,h2,h3{font-family:'Space Grotesk',sans-serif!important;color:#f5f8ff;}
.hero{padding:1.6rem 1.8rem;border-radius:22px;background:linear-gradient(110deg,#1b3b59,#202c49 60%,#50343a);border:1px solid #49617d;box-shadow:0 16px 45px #0005;margin-bottom:1.2rem;}
.kicker{color:#70e2ec;font-size:.78rem;font-weight:800;letter-spacing:.16em;text-transform:uppercase;}
.hero-title{font-family:'Space Grotesk',sans-serif;font-size:clamp(2rem,4vw,3rem);font-weight:700;color:white;margin:.2rem 0;}
.hero-sub{color:#c6d5e9;margin:0;}
.pill{display:inline-block;padding:.3rem .7rem;border-radius:99px;background:#48d7e822;border:1px solid #48d7e866;color:#9aF3f5;font-size:.78rem;font-weight:700;margin:.5rem .3rem 0 0;}
.metric{background:linear-gradient(145deg,#1d2c48,#172238);border:1px solid #49617d66;border-radius:16px;padding:1rem 1.1rem;min-height:105px;box-shadow:0 8px 24px #0003;}
.metric-label{color:#aebdd3;font-size:.76rem;font-weight:700;text-transform:uppercase;letter-spacing:.07em;}
.metric-value{color:#fff;font-family:'Space Grotesk',sans-serif;font-size:1.8rem;font-weight:700;margin-top:.2rem;}
.metric-note{color:#91a5c3;font-size:.75rem;}
.panel{background:#17243bcc;border:1px solid #49617d66;border-radius:17px;padding:1rem 1.2rem;margin:.4rem 0 1rem;}
.status{padding:.9rem 1.1rem;border-radius:13px;font-weight:800;margin:.6rem 0 1rem;}
.fire{background:#ff5d6c22;color:#ffabb2;border:1px solid #ff5d6c88;}
.smoke{background:#ff9b5422;color:#ffc18f;border:1px solid #ff9b5488;}
.normal{background:#42d39222;color:#91e9be;border:1px solid #42d39277;}
div.stButton>button,div.stDownloadButton>button{border-radius:10px;background:linear-gradient(100deg,#147d9b,#2866a4);border:1px solid #48d7e877;color:white;font-weight:700;}
[data-testid="stFileUploader"]{background:#1c2a4388;border:1px dashed #6ca5c5;border-radius:13px;}
</style>
""", unsafe_allow_html=True)


def metric_card(label, value, note=""):
    st.markdown(
        f'<div class="metric"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',
        unsafe_allow_html=True,
    )


def bgr_to_rgb(frame):
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def show_status(summary):
    status = summary.get("status", "normal")
    css, message = {
        "fire": ("fire", "🔥 FIRE DETECTED — immediate attention required"),
        "smoke": ("smoke", "⚠️ SMOKE DETECTED — investigate the area"),
    }.get(status, ("normal", "✓ NO FIRE OR SMOKE DETECTED IN THIS INPUT"))
    st.markdown(
        f'<div class="status {css}">{message}'
        f'<span style="float:right">Fire: {summary.get("fire_count",0)} &nbsp;|&nbsp; '
        f'Smoke: {summary.get("smoke_count",0)}</span></div>',
        unsafe_allow_html=True,
    )


def detection_table(dets):
    rows = [
        {
            "Class": d.get("class", "unknown").title(),
            "Confidence": f'{d.get("confidence", 0) * 100:.1f}%',
            "Bounding box": str(tuple(d.get("box", []))),
        }
        for d in dets
    ]
    return pd.DataFrame(rows, columns=["Class", "Confidence", "Bounding box"])


def log_incident(source, filename, summary, ms, note=""):
    st.session_state.history.insert(0, new_entry(source, filename, summary, ms, note))


@st.cache_resource(show_spinner="Loading FireWatch YOLOv8s model...")
def get_model(path):
    return load_model(path)


if "history" not in st.session_state:
    st.session_state.history = []

# Sidebar
with st.sidebar:
    st.markdown("## 🔥 FireWatch")
    st.caption("AI-powered fire & smoke monitoring")
    page = st.radio(
        "DASHBOARD",
        ["Overview", "Image analysis", "Video analysis", "Webcam", "Model evaluation", "Incident history"],
    )
    st.markdown("---")
    st.markdown("### Detection settings")
    conf = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
    imgsz = st.select_slider("Inference image size", [320, 416, 512, 640], value=640)
    frame_skip = st.slider("Video frame interval", 1, 10, 2) if page == "Video analysis" else 1
    gpu = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if gpu else "CPU"
    st.markdown("---")
    st.caption(f"Compute available: {device_name}")
    st.caption(f"Model weights: {WEIGHTS.name}")
    st.caption("Classes: Fire · Smoke")
    st.markdown("---")
    st.caption("AI assistance only. Verify alerts and follow emergency procedures.")

# Header
st.markdown("""
<div class="hero">
 <div class="kicker">Computer vision · Deep learning · Safety monitoring</div>
 <div class="hero-title">🔥 FireWatch Dashboard</div>
 <p class="hero-sub">A lightweight AI framework for detecting fire and smoke in images, videos and camera feeds.</p>
 <span class="pill">YOLOv8s fine-tuned</span><span class="pill">Fire detection</span>
 <span class="pill">Smoke detection</span><span class="pill">AI monitoring</span>
</div>
""", unsafe_allow_html=True)

# Load weights only on inference pages
model = None
if page in ["Image analysis", "Video analysis", "Webcam"]:
    if not WEIGHTS.exists():
        st.error(f"Model file not found: {WEIGHTS}")
        st.info("Keep best_yolov8s.pt in the main DEL-AAT folder.")
        st.stop()
    try:
        model = get_model(str(WEIGHTS))
    except Exception as exc:
        st.error(f"Could not load model: {exc}")
        st.stop()

# Overview
if page == "Overview":
    st.subheader("Project overview")
    cols = st.columns(4)
    for col, label, value, note in zip(
        cols,
        ["Detection classes", "Model", "Test images", "Test mAP@0.5"],
        ["02", "YOLOv8s", "637", "46.33%"],
        ["Fire and smoke", "Fine-tuned", "Held-out test split", "Measured test result"],
    ):
        with col:
            metric_card(label, value, note)
    left, right = st.columns([1.3, 1])
    with left:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("### Welcome to FireWatch")
        st.write("Select a workspace from the sidebar to analyse images, process videos, use a webcam or review model evaluation.")
        st.markdown("- **Image analysis:** upload a photo and inspect predicted boxes.\n- **Video analysis:** process a video and download its annotated output.\n- **Webcam:** capture a snapshot or run live detection.\n- **Model evaluation:** review measured test metrics.")
        st.markdown("</div>", unsafe_allow_html=True)
    with right:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("### Current model snapshot")
        st.write(f"**Weights:** `{WEIGHTS.name}`")
        st.write(f"**Compute:** `{device_name}`")
        st.write("**Test precision:** 48.83%")
        st.write("**Test recall:** 48.34%")
        st.markdown("</div>", unsafe_allow_html=True)
    st.info("Object-detection metrics such as mAP are not the same as ordinary classification accuracy.")

# Image analysis
elif page == "Image analysis":
    st.subheader("🖼️ Image analysis")
    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp", "webp"])
    if uploaded:
        try:
            image = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
            frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            with st.spinner("Analysing image..."):
                annotated, dets, ms = detect(model, frame, conf, imgsz)
            summary = summarize(dets)
            show_status(summary)
            a, b = st.columns(2)
            with a:
                st.markdown("#### Original image")
                st.image(image, use_container_width=True)
            with b:
                st.markdown("#### AI detection result")
                st.image(bgr_to_rgb(annotated), use_container_width=True)
            m = st.columns(4)
            values = [
                ("Fire detections", summary.get("fire_count", 0)),
                ("Smoke detections", summary.get("smoke_count", 0)),
                ("Top confidence", f'{max(summary.get("max_fire_conf",0),summary.get("max_smoke_conf",0))*100:.1f}%'),
                ("Inference time", f"{ms:.1f} ms"),
            ]
            for col, (label, value) in zip(m, values):
                with col:
                    metric_card(label, value)
            st.markdown("#### Detection details")
            st.dataframe(detection_table(dets), use_container_width=True, hide_index=True)
            ok, data = cv2.imencode(".png", annotated)
            if ok:
                st.download_button("⬇️ Download annotated image", data.tobytes(),
                                   f"firewatch_{Path(uploaded.name).stem}.png", "image/png")
            key = (uploaded.name, uploaded.size, conf, imgsz)
            if st.session_state.get("last_image_key") != key:
                st.session_state.last_image_key = key
                log_incident("Image", uploaded.name, summary, ms)
        except Exception as exc:
            st.error(f"Image analysis failed: {exc}")

# Video analysis
elif page == "Video analysis":
    st.subheader("🎞️ Video analysis")
    st.caption("Upload a video, analyse selected frames and download the annotated result.")
    uploaded = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"])
    if uploaded:
        suffix = Path(uploaded.name).suffix or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded.getvalue())
            input_path = tmp.name
        st.video(input_path)
        if st.button("▶ Start video detection", type="primary"):
            cap = cv2.VideoCapture(input_path)
            if not cap.isOpened():
                st.error("Could not open the video. Try MP4 or AVI.")
            else:
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
                fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                output_path = OUTPUTS / f"firewatch_{int(time.time())}.mp4"
                writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
                progress, preview, stats = st.progress(0.0), st.empty(), st.empty()
                idx = processed = fire_frames = smoke_frames = 0
                max_fire = max_smoke = 0.0
                times = []
                first_fire = first_smoke = None
                try:
                    while True:
                        ok, frame = cap.read()
                        if not ok:
                            break
                        idx += 1
                        if (idx - 1) % frame_skip:
                            writer.write(frame)
                            progress.progress(min(idx / total, 1.0))
                            continue
                        annotated, dets, ms = detect(model, frame, conf, imgsz)
                        summary = summarize(dets)
                        processed += 1
                        times.append(ms)
                        if summary.get("fire_count", 0):
                            fire_frames += 1
                            first_fire = first_fire if first_fire is not None else idx / fps
                        if summary.get("smoke_count", 0):
                            smoke_frames += 1
                            first_smoke = first_smoke if first_smoke is not None else idx / fps
                        max_fire = max(max_fire, summary.get("max_fire_conf", 0))
                        max_smoke = max(max_smoke, summary.get("max_smoke_conf", 0))
                        writer.write(annotated)
                        preview.image(bgr_to_rgb(annotated), use_container_width=True)
                        stats.caption(f"Frame {idx}/{total} · analysed {processed} · fire frames {fire_frames} · smoke frames {smoke_frames} · {ms:.1f} ms/frame")
                        progress.progress(min(idx / total, 1.0))
                finally:
                    cap.release()
                    writer.release()
                avg_ms = float(np.mean(times)) if times else 0.0
                status = "fire" if fire_frames else "smoke" if smoke_frames else "normal"
                summary = {"status": status, "fire_count": fire_frames, "smoke_count": smoke_frames,
                           "max_fire_conf": max_fire, "max_smoke_conf": max_smoke,
                           "total": fire_frames + smoke_frames}
                note = f"{processed} frames analysed; fire in {fire_frames}; smoke in {smoke_frames}"
                if first_fire is not None:
                    note += f"; first fire at {first_fire:.1f}s"
                if first_smoke is not None:
                    note += f"; first smoke at {first_smoke:.1f}s"
                log_incident("Video", uploaded.name, summary, avg_ms, note)
                st.success(f"Video processing complete. {note}.")
                if output_path.exists() and output_path.stat().st_size:
                    st.video(str(output_path))
                    st.download_button("⬇️ Download annotated video", output_path.read_bytes(),
                                       output_path.name, "video/mp4")

# Webcam
elif page == "Webcam":
    st.subheader("📷 Webcam monitoring")
    snap_tab, live_tab = st.tabs(["📸 Snapshot", "🎥 Live camera"])
    with snap_tab:
        shot = st.camera_input("Take a picture")
        if shot:
            image = Image.open(shot).convert("RGB")
            frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            annotated, dets, ms = detect(model, frame, conf, imgsz)
            summary = summarize(dets)
            show_status(summary)
            a, b = st.columns(2)
            with a:
                st.image(image, caption="Camera snapshot", use_container_width=True)
            with b:
                st.image(bgr_to_rgb(annotated), caption="Detection result", use_container_width=True)
            st.dataframe(detection_table(dets), use_container_width=True, hide_index=True)
            ok, data = cv2.imencode(".png", annotated)
            if ok:
                st.download_button("⬇️ Download snapshot", data.tobytes(), "firewatch_snapshot.png", "image/png")
            if st.button("Save snapshot to incident history"):
                log_incident("Webcam snapshot", "camera", summary, ms)
                st.success("Snapshot saved to this session's history.")
    with live_tab:
        st.warning("Live mode runs continuously. Untick the checkbox to stop.")
        live = st.checkbox("Start live webcam detection")
        if live:
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                st.error("Could not open webcam. Close other camera apps and retry.")
            else:
                status_box, image_box = st.empty(), st.empty()
                try:
                    while live:
                        ok, frame = cap.read()
                        if not ok:
                            st.error("Could not read webcam frame.")
                            break
                        annotated, dets, ms = detect(model, frame, conf, imgsz)
                        summary = summarize(dets)
                        status_box.markdown(f"### Live status: {summary.get('status','normal').upper()} · {ms:.1f} ms")
                        image_box.image(bgr_to_rgb(annotated), use_container_width=True)
                        time.sleep(0.02)
                finally:
                    cap.release()

# Model evaluation
elif page == "Model evaluation":
    st.subheader("📊 Model evaluation")
    metrics_file = OUTPUTS / "metrics.json"
    if metrics_file.exists():
        data = json.loads(metrics_file.read_text(encoding="utf-8"))
        st.caption(f"Evaluation split: {data.get('split', 'not specified')}")
        cols = st.columns(4)
        for col, label, key in zip(cols, ["Precision", "Recall", "mAP@0.5", "mAP@0.5:0.95"],
                                   ["precision", "recall", "mAP50", "mAP"]):
            with col:
                value = data.get(key)
                metric_card(label, f"{value:.3f}" if isinstance(value, (int, float)) else "N/A")
        if "per_class" in data:
            st.dataframe(pd.DataFrame(data["per_class"]), use_container_width=True, hide_index=True)
        for filename, caption in [("confusion_matrix.png", "Confusion matrix"),
                                  ("confusion_matrix_normalized.png", "Normalised confusion matrix")]:
            path = OUTPUTS / filename
            if path.exists():
                st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.info("Showing the test results from your completed evaluation (637 test images).")
        cols = st.columns(4)
        for col, label, value in zip(cols, ["Precision", "Recall", "mAP@0.5", "mAP@0.5:0.95"],
                                     ["48.83%", "48.34%", "46.33%", "18.22%"]):
            with col:
                metric_card(label, value, "Held-out test split")

# Incident history
elif page == "Incident history":
    st.subheader("🧾 Incident history")
    if st.session_state.history:
        df = to_dataframe(st.session_state.history)
        st.dataframe(df, use_container_width=True, hide_index=True)
        left, right, _ = st.columns([1.2, 1.2, 5])
        with left:
            st.download_button("⬇️ Download CSV", df.to_csv(index=False).encode("utf-8"),
                               "firewatch_incident_history.csv", "text/csv")
        with right:
            if st.button("Clear history"):
                st.session_state.history = []
                st.rerun()
    else:
        st.info("No incidents logged in this session yet. Run an image, video or webcam analysis.")

st.markdown("---")
st.markdown('<div style="text-align:center;color:#91a5c3;font-size:.82rem">🔥 FireWatch · YOLOv8s Fire & Smoke Detection · AI-assisted monitoring</div>',
            unsafe_allow_html=True)
