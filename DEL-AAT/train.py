
import argparse
import shutil
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--fraction", type=float, default=0.1)
    args = parser.parse_args()

    data_yaml = ROOT / "dataset" / "data.yaml"

    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")

    model = YOLO("yolov8n.pt")

    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        fraction=args.fraction,
        device="cpu",
        workers=0,
        project=str(ROOT / "runs"),
        name="firewatch",
        exist_ok=True
    )

    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    shutil.copy(best, ROOT / "best.pt")
    print("Training completed! best.pt saved in project folder.")

if __name__ == "__main__":
    main()
