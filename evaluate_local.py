
from ultralytics import YOLO

print("Loading FireWatch model...")

model = YOLO("best_yolov8s.pt")

print("Starting test evaluation...")

metrics = model.val(
    data="Dataset/data_local.yaml",
    split="test",
    imgsz=640,
    batch=2,
    device=0,
    workers=0,
    plots=False
)

print("\n===== FIREWATCH TEST RESULTS =====")
print(f"Precision: {metrics.box.mp * 100:.2f}%")
print(f"Recall: {metrics.box.mr * 100:.2f}%")
print(f"mAP@0.5: {metrics.box.map50 * 100:.2f}%")
print(f"mAP@0.5:0.95: {metrics.box.map * 100:.2f}%")
print("==================================")

