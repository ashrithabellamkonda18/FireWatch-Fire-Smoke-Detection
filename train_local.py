
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import shutil
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent

def main():

    data_yaml = ROOT / "Dataset" / "data_local.yaml"

    print("=" * 50)
    print("FIREWATCH YOLOv8s TRAINING")
    print("=" * 50)

    print("Dataset:", data_yaml)
    print("GPU: NVIDIA RTX 4050")
    print("Classes: Fire and Smoke")

    # Load pretrained YOLOv8 Small
    model = YOLO("yolov8s.pt")

    # Start training
    model.train(
        data=str(data_yaml),
        epochs=40,
        imgsz=640,
        batch=2,
        device=0,
        workers=0,
        fraction=1.0,
        patience=10,
        pretrained=True,
        amp=True,
        cache=False,
        plots=True,
        save=True,
        seed=42,
        project=str(ROOT / "runs"),
        name="firewatch_yolov8s_local",
        exist_ok=True
    )

    # Locate the best checkpoint
    best = Path(model.trainer.save_dir) / "weights" / "best.pt"

    if not best.exists():
        raise FileNotFoundError("Training best.pt was not created!")

    # Preserve existing application model
    destination = ROOT / "best_yolov8s.pt"
    shutil.copy2(best, destination)

    print("\n" + "=" * 50)
    print("FIREWATCH TRAINING COMPLETED!")
    print("New model:", destination)
    print("=" * 50)


if __name__ == "__main__":
    main()
