import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO
from utils.dataset import prepare_yaml

ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--fraction", type=float, default=0.2)
    ap.add_argument("--dataset", default="dataset")
    ap.add_argument("--device", default="cpu")   # use 0 on a GPU / Colab
    args = ap.parse_args()

    data_yaml, names, _ = prepare_yaml(args.dataset)
    model = YOLO("yolov8n.pt")
    model.train(
        data=str(data_yaml), epochs=args.epochs, imgsz=args.imgsz,
        batch=args.batch, fraction=args.fraction, device=args.device,
        workers=0, project=str(ROOT / "runs"), name="firewatch", exist_ok=True,
    )
    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    shutil.copy(best, ROOT / "best.pt")
    print("Training completed! best.pt saved in project folder.")


if __name__ == "__main__":
    main()