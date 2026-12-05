
from ultralytics import YOLO

model = YOLO("best_yolov8s.pt")

results = model.predict(
    source="fire-test.mp4",
    conf=0.25,
    imgsz=640,
    device=0,
    save=True,
    show=False
)

print("FireWatch video detection completed!")
print("Check the runs/detect folder for output.")

