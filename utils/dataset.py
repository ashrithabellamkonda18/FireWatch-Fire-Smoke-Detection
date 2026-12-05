"""Dataset helpers.  Check a dataset:  python utils/dataset.py dataset"""
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_yaml(dataset):
    d = Path(dataset)
    if not d.is_absolute():
        d = ROOT / d
    if not d.exists():          # tolerate "Dataset" vs "dataset"
        for p in ROOT.iterdir():
            if p.is_dir() and p.name.lower() == str(dataset).lower():
                d = p
    hits = [d / "data.yaml"] + sorted(d.rglob("data.yaml"))
    for h in hits:
        if h.exists():
            return h
    raise FileNotFoundError(f"data.yaml not found inside {d}")


def prepare_yaml(dataset="dataset", verbose=True):
    """Write data_fixed.yaml with correct absolute paths.
    Returns (yaml_path, class_names, has_test)."""
    src = find_yaml(dataset)
    base = src.parent
    cfg = yaml.safe_load(src.read_text())
    names = cfg["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]

    def split_dir(*cands):
        for c in cands:
            p = base / c / "images"
            if p.exists():
                return p
        return None

    train = split_dir("train")
    val = split_dir("valid", "val")
    test = split_dir("test")
    if train is None or val is None:
        raise FileNotFoundError(f"train/valid image folders not found in {base}")

    fixed = {"path": str(base), "train": str(train), "val": str(val),
             "nc": len(names), "names": names}
    if test is not None:
        fixed["test"] = str(test)
    out = base / "data_fixed.yaml"
    out.write_text(yaml.safe_dump(fixed, sort_keys=False))

    if verbose:
        print("Classes:", names)
        for label, p in (("train", train), ("valid", val), ("test", test)):
            if p is None:
                print(f"{label}: (none)")
                continue
            n_img = sum(1 for f in p.iterdir() if f.suffix.lower() in IMG_EXT)
            counts = [0] * len(names)
            for lf in (p.parent / "labels").glob("*.txt"):
                for line in lf.read_text().splitlines():
                    if line.strip():
                        counts[int(float(line.split()[0]))] += 1
            print(f"{label}: {n_img} images | boxes per class:",
                  dict(zip(names, counts)))
        if len(names) == 1:
            print("NOTE: only one class - fire and smoke are combined (mention as a limitation).")
    return out, names, test is not None


if __name__ == "__main__":
    prepare_yaml(sys.argv[1] if len(sys.argv) > 1 else "dataset")