
"""FireWatch model loading and GPU-accelerated detection."""

import time
from pathlib import Path

import torch
from ultralytics import YOLO


# Automatically select NVIDIA GPU when available
DEVICE = 0 if torch.cuda.is_available() else "cpu"


def load_model(path):
    p = Path(path)

    if not p.exists():
        raise FileNotFoundError(f"Model file not found: {p}")

    model = YOLO(str(p))

    print("FireWatch model loaded successfully!")
    print("Detection device:", torch.cuda.get_device_name(0)
          if torch.cuda.is_available() else "CPU")

    return model


def detect(model, frame, conf=0.25, imgsz=640):
    """Detect fire and smoke in a BGR image."""

    start_time = time.perf_counter()

    result = model.predict(
        source=frame,
        conf=conf,
        imgsz=imgsz,
        device=DEVICE,
        verbose=False
    )[0]

    inference_ms = (time.perf_counter() - start_time) * 1000

    annotated = result.plot()

    detections = []

    for box in result.boxes:
        x1, y1, x2, y2 = map(
            int, box.xyxy[0].tolist()
        )

        detections.append({
            "class": result.names[int(box.cls[0])],
            "confidence": float(box.conf[0]),
            "box": [x1, y1, x2, y2]
        })

    return annotated, detections, inference_ms


def summarize(detections):

    fire = [
        d["confidence"]
        for d in detections
        if "fire" in d["class"].lower()
    ]

    smoke = [
        d["confidence"]
        for d in detections
        if "smoke" in d["class"].lower()
    ]

    status = (
        "fire" if fire
        else "smoke" if smoke
        else "normal"
    )

    return {
        "status": status,
        "fire_count": len(fire),
        "smoke_count": len(smoke),
        "max_fire_conf": max(fire) if fire else 0.0,
        "max_smoke_conf": max(smoke) if smoke else 0.0,
        "total": len(detections)
    }
