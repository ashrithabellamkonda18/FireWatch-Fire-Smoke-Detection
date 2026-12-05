
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent / "data"
splits = ["train", "val", "test"]

class_counts = Counter()

for split in splits:
    image_dir = ROOT / split / "images"
    label_dir = ROOT / split / "labels"

    images = [
        p for p in image_dir.iterdir()
        if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]
    ]

    missing = 0
    invalid = 0

    for img in images:
        label = label_dir / (img.stem + ".txt")

        if not label.exists():
            missing += 1
            continue

        for line_number, line in enumerate(
            label.read_text(encoding="utf-8").splitlines(), start=1
        ):
            values = line.split()

            try:
                if len(values) != 5:
                    raise ValueError("Expected 5 values")

                cls = int(values[0])
                coords = [float(x) for x in values[1:]]

                if cls not in [0, 1]:
                    raise ValueError("Invalid class ID")

                if not all(0 <= x <= 1 for x in coords):
                    raise ValueError("Coordinate outside 0-1")

                if coords[2] <= 0 or coords[3] <= 0:
                    raise ValueError("Invalid box dimensions")

                class_counts[cls] += 1

            except ValueError as error:
                invalid += 1
                print(f"PROBLEM: {split}/{label.name}, line {line_number}")
                print(f"Reason: {error}")
                print(f"Content: {line}\n")

    print(f"\n{split.upper()}")
    print("Images:", len(images))
    print("Missing labels:", missing)
    print("Invalid rows:", invalid)

print("\nCLASS COUNTS")
print("Smoke (0):", class_counts[0])
print("Fire (1):", class_counts[1])