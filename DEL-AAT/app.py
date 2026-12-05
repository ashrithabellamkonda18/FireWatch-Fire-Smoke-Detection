"""FireWatch - real-time fire and smoke detection dashboard (YOLOv8n, CPU)."""
import json
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from utils.detector import detect, load_model, summarize
from utils.history import new_entry, to_dataframe

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "best.pt"
OUTPUTS = ROOT / "outputs"
OUTPUTS.mkdir(exist_ok=True)

st.set_page_config(page_title="FireWatch", page_icon="🔥", layout="wide")


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading YOLOv8n model...")
def get_model(path):
    return load_model(path)


def bgr_to_rgb(frame):
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def banner(status, summary=None):
    """Green / orange / red status banner."""
    if status == "fire":
        color, text = "#C92A2A", "🔥 FIRE DETECTED - take action immediately"
    elif status == "smoke":
        color, text = "#E8590C", "⚠️ SMOKE DETECTED - possible fire risk"
    else:
        color, text = "#2B8A3E", "✅ NORMAL - no fire or smoke detected"
    extra = ""
    if summary and summary["total"]:
        extra = (f" &nbsp;|&nbsp; Fire: {summary['fire_count']} "
                 f"&nbsp; Smoke: {summary['smoke_count']}")
    return (
        f"<div style='background:{color};color:white;padding:14px 18px;"
        f"border-radius:10px;font-size:18px;font-weight:600'>{text}{extra}</div>"
    )


def detections_table(dets):
    if not dets:
        return pd.DataFrame(columns=["Class", "Confidence (%)", "Box (x1,y1,x2,y2)"])
    return pd.DataFrame(
        [
            {
                "Class": d["class"],
                "Confidence (%)": round(d["confidence"] * 100, 1),
                "Box (x1,y1,x2,y2)": str(tuple(d["box"])),
            }
            for d in dets
        ]
    )


def add_history(entry):
    st.session_state.history.insert(0, entry)


if "history" not in st.session_state:
    st.session_state.history = []

# --------------------------------------------------------------------------
# Header + sidebar
# --------------------------------------------------------------------------
st.markdown(
    "<h1 style='margin-bottom:0'>🔥 FireWatch</h1>"
    "<p style='color:#868E96;margin-top:0'>A Lightweight Deep Learning Framework "
    "for Real-Time Fire and Smoke Detection in General Environments</p>",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Settings")
    mode = st.radio("Input source", ["Image", "Video", "Webcam", "Model evaluation"])
    conf = st.slider("Detection confidence", 0.05, 0.95, 0.25, 0.05)
    imgsz = st.select_slider("Inference size (px)", [320, 416, 512, 640], value=640,
                             help="Smaller = faster on CPU, larger = more accurate")
    if mode == "Video":
        skip = st.slider("Process every Nth frame", 1, 10, 3,
                         help="Higher = faster video processing on CPU")
    st.caption("Device: CPU  |  Model: YOLOv8n (fine-tuned)")

if mode != "Model evaluation":
    try:
        model = get_model(str(WEIGHTS))
    except FileNotFoundError as err:
        st.error(str(err))
        st.info("Run `python train.py` (or use Google Colab) to create best.pt, "
                "then restart the app.")
        st.stop()

# --------------------------------------------------------------------------
# Image mode
# --------------------------------------------------------------------------
if mode == "Image":
    up = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp", "webp"])
    if up:
        image = ImageOps.exif_transpose(Image.open(up)).convert("RGB")
        frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        annotated, dets, ms = detect(model, frame, conf, imgsz)
        summary = summarize(dets)

        st.markdown(banner(summary["status"], summary), unsafe_allow_html=True)
        st.write("")
        c1, c2 = st.columns(2)
        c1.subheader("Uploaded image")
        c1.image(image, use_container_width=True)
        c2.subheader("Detection result")
        c2.image(bgr_to_rgb(annotated), use_container_width=True)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Fire detections", summary["fire_count"])
        m2.metric("Smoke detections", summary["smoke_count"])
        m3.metric("Top confidence",
                  f"{max(summary['max_fire_conf'], summary['max_smoke_conf']) * 100:.1f}%")
        m4.metric("Inference time", f"{ms:.0f} ms")
        st.dataframe(detections_table(dets), use_container_width=True, hide_index=True)

        ok, png = cv2.imencode(".png", annotated)
        if ok:
            out_path = OUTPUTS / f"result_{int(time.time())}.png"
            out_path.write_bytes(png.tobytes())
            st.download_button("⬇️ Download processed image", png.tobytes(),
                               file_name=f"firewatch_{up.name.rsplit('.', 1)[0]}.png",
                               mime="image/png")

        key = (up.name, up.size, conf, imgsz)
        if st.session_state.get("last_image_key") != key:
            st.session_state.last_image_key = key
            add_history(new_entry("Image", up.name, summary, ms))

# --------------------------------------------------------------------------
# Video mode
# --------------------------------------------------------------------------
elif mode == "Video":
    up = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"])
    if up:
        suffix = Path(up.name).suffix or ".mp4"
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        tmp.write(up.read())
        tmp.close()

        c1, c2 = st.columns(2)
        c1.subheader("Uploaded video")
        c1.video(tmp.name)
        c2.subheader("Frame-by-frame detection")
        frame_slot = c2.empty()
        banner_slot = st.empty()
        progress = st.progress(0.0)
        stats_slot = st.empty()

        if st.button("▶ Start detection", type="primary"):
            cap = cv2.VideoCapture(tmp.name)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            idx = processed = fire_frames = smoke_frames = 0
            first_fire = first_smoke = None
            best_conf = 0.0
            times = []

            while cap.isOpened():
                ok, frame = cap.read()
                if not ok:
                    break
                idx += 1
                if (idx - 1) % skip:
                    continue
                annotated, dets, ms = detect(model, frame, conf, imgsz)
                summary = summarize(dets)
                processed += 1
                times.append(ms)
                if summary["fire_count"]:
                    fire_frames += 1
                    first_fire = first_fire if first_fire is not None else idx / fps
                if summary["smoke_count"]:
                    smoke_frames += 1
                    first_smoke = first_smoke if first_smoke is not None else idx / fps
                best_conf = max(best_conf, summary["max_fire_conf"],
                                summary["max_smoke_conf"])

                frame_slot.image(bgr_to_rgb(annotated), use_container_width=True)
                banner_slot.markdown(banner(summary["status"], summary),
                                     unsafe_allow_html=True)
                progress.progress(min(idx / total, 1.0))
                stats_slot.caption(
                    f"Frame {idx}/{total} | processed {processed} | "
                    f"fire frames {fire_frames} | smoke frames {smoke_frames} | "
                    f"{ms:.0f} ms/frame")
            cap.release()
            progress.progress(1.0)

            avg_ms = float(np.mean(times)) if times else 0.0
            overall = ("fire" if fire_frames else "smoke" if smoke_frames else "normal")
            note = (f"{processed} frames processed; fire in {fire_frames}, "
                    f"smoke in {smoke_frames}")
            if first_fire is not None:
                note += f"; first fire at {first_fire:.1f}s"
            elif first_smoke is not None:
                note += f"; first smoke at {first_smoke:.1f}s"
            add_history(new_entry(
                "Video", up.name,
                {"status": overall, "fire_count": fire_frames,
                 "smoke_count": smoke_frames, "max_fire_conf": best_conf,
                 "max_smoke_conf": 0.0, "total": fire_frames + smoke_frames},
                avg_ms, note))
            st.success(f"Finished. {note}. Average inference {avg_ms:.0f} ms/frame.")
        # temp file is small; remove on next run by OS temp cleanup

# --------------------------------------------------------------------------
# Webcam mode
# --------------------------------------------------------------------------
elif mode == "Webcam":
    tab_snap, tab_live = st.tabs(["📸 Snapshot", "🎥 Live stream"])

    with tab_snap:
        shot = st.camera_input("Take a picture")
        if shot:
            image = Image.open(shot).convert("RGB")
            frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            annotated, dets, ms = detect(model, frame, conf, imgsz)
            summary = summarize(dets)
            st.markdown(banner(summary["status"], summary), unsafe_allow_html=True)
            st.image(bgr_to_rgb(annotated), use_container_width=True)
            st.dataframe(detections_table(dets), use_container_width=True,
                         hide_index=True)
            if st.button("Save to incident history"):
                add_history(new_entry("Webcam snapshot", "camera", summary, ms))

    with tab_live:
        st.caption("Uses your computer's default webcam (index 0). "
                   "Untick the box to stop.")
        run = st.checkbox("Start live webcam detection")
        live_banner = st.empty()
        live_frame = st.empty()
        if run:
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                st.error("Could not open the webcam. Close other apps that use "
                         "the camera and try again.")
            last_logged = 0.0
            while run and cap.isOpened():
                ok, frame = cap.read()
                if not ok:
                    break
                annotated, dets, ms = detect(model, frame, conf, imgsz)
                summary = summarize(dets)
                live_banner.markdown(banner(summary["status"], summary),
                                     unsafe_allow_html=True)
                live_frame.image(bgr_to_rgb(annotated), use_container_width=True)
                if summary["status"] != "normal" and time.time() - last_logged > 10:
                    last_logged = time.time()
                    add_history(new_entry("Webcam live", "camera", summary, ms))
            cap.release()

# --------------------------------------------------------------------------
# Model evaluation page (real numbers only, from evaluate.py)
# --------------------------------------------------------------------------
else:
    st.subheader("Model evaluation")
    metrics_file = OUTPUTS / "metrics.json"
    if not metrics_file.exists():
        st.warning("No evaluation results yet. Run `python evaluate.py` in the "
                   "terminal; it computes real metrics on the dataset's "
                   f"test split and saves them to {metrics_file.name}.")
    else:
        m = json.loads(metrics_file.read_text())
        st.caption(f"Computed on the dataset's '{m['split']}' split.")
        c = st.columns(5)
        c[0].metric("Precision", f"{m['precision']:.3f}")
        c[1].metric("Recall", f"{m['recall']:.3f}")
        c[2].metric("F1-score", f"{m['f1']:.3f}")
        c[3].metric("mAP@0.5", f"{m['mAP50']:.3f}")
        c[4].metric("Inference", f"{m['speed_ms_per_image'].get('inference', 0):.1f} ms")
        st.write("**Per-class results**")
        st.dataframe(pd.DataFrame(m["per_class"]).round(3), use_container_width=True,
                     hide_index=True)
        cm = OUTPUTS / "confusion_matrix.png"
        cmn = OUTPUTS / "confusion_matrix_normalized.png"
        cols = st.columns(2)
        if cm.exists():
            cols[0].image(str(cm), caption="Confusion matrix")
        if cmn.exists():
            cols[1].image(str(cmn), caption="Normalised confusion matrix")

# --------------------------------------------------------------------------
# Incident history (always visible)
# --------------------------------------------------------------------------
st.divider()
st.subheader("Incident history")
if st.session_state.history:
    df = to_dataframe(st.session_state.history)
    st.dataframe(df, use_container_width=True, hide_index=True)
    b1, b2, _ = st.columns([1, 1, 4])
    b1.download_button("⬇️ Download CSV", df.to_csv(index=False).encode(),
                       file_name="firewatch_history.csv", mime="text/csv")
    if b2.button("Clear history"):
        st.session_state.history = []
        st.rerun()
else:
    st.caption("No detections logged yet.")
