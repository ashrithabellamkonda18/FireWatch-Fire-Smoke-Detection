"""Compute REAL evaluation metrics for best.pt and save them for the app.

    python evaluate.py

Writes outputs/metrics.json and outputs/confusion_matrix.png.
Uses the test split if it exists, otherwise the validation split.
"""
import argparse
import json
import shutil
from pathlib import Path

from ultralytics import YOLO

from utils.dataset import prepare_yaml

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT / "best.pt"))
    ap.add_argument("--dataset", default="dataset")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25,
                    help="confidence threshold for the confusion matrix")
    args = ap.parse_args()

    data_yaml, names, has_test = prepare_yaml(args.dataset, verbose=False)
    split = "test" if has_test else "val"

    model = YOLO(args.weights)
    res = model.val(
        data=str(data_yaml), split=split, imgsz=args.imgsz, conf=args.conf,
        device="cpu", plots=True, project=str(OUT.resolve()), name="eval",
        exist_ok=True,
    )

    precision = float(res.box.mp)
    recall = float(res.box.mr)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    per_class = []
    for i, c in enumerate(res.box.ap_class_index):
        p, r = float(res.box.p[i]), float(res.box.r[i])
        per_class.append({
            "class": res.names[int(c)],
            "precision": p,
            "recall": r,
            "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "mAP50": float(res.box.ap50[i]),
        })

    metrics = {
        "split": split,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mAP50": float(res.box.map50),
        "mAP50_95": float(res.box.map),
        "speed_ms_per_image": {k: float(v) for k, v in res.speed.items()},
        "per_class": per_class,
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))

    save_dir = Path(res.save_dir)
    for name in ("confusion_matrix.png", "confusion_matrix_normalized.png"):
        if (save_dir / name).exists():
            shutil.copy(save_dir / name, OUT / name)

    print(json.dumps(metrics, indent=2))
    print(f"\nSaved to {OUT / 'metrics.json'}")


if __name__ == "__main__":
    main()
