
from pathlib import Path
from collections import Counter
import shutil

PROJECT = Path(__file__).resolve().parent
OUTPUT = PROJECT / "classification_data"

# Find the original D-Fire dataset
matches = []

for folder in PROJECT.iterdir():
    if folder.is_dir():
        candidates = [folder]
        candidates.extend(
            item for item in folder.iterdir()
            if item.is_dir()
        )

        for candidate in candidates:
            if all(
                (candidate / s / "images").is_dir()
                and (candidate / s / "labels").is_dir()
                for s in ["train", "val", "test"]
            ):
                matches.append(candidate)

if len(matches) != 1:
    raise RuntimeError(
        f"Expected one dataset folder, found: {matches}"
    )

SOURCE = matches[0]
print("Source dataset:", SOURCE)

categories = ["fire", "smoke", "normal", "fire_smoke"]
extensions = {".jpg", ".jpeg", ".png", ".bmp"}

for split in ["train", "val", "test"]:
    counts = Counter()

    image_dir = SOURCE / split / "images"
    label_dir = SOURCE / split / "labels"

    for image in image_dir.iterdir():
        if image.suffix.lower() not in extensions:
            continue

        label = label_dir / f"{image.stem}.txt"

        if not label.exists():
            raise FileNotFoundError(
                f"Missing label for {image.name}"
            )

        # Determine image-level classes from annotation IDs.
        # Geometry is not needed for image classification.
        classes = set()

        for line in label.read_text(
            encoding="utf-8"
        ).splitlines():
            values = line.split()

            if not values:
                continue

            try:
                class_id = int(values[0])
                if class_id in [0, 1]:
                    classes.add(class_id)
            except ValueError:
                continue

        if classes == {0}:
            category = "smoke"
        elif classes == {1}:
            category = "fire"
        elif classes == {0, 1}:
            category = "fire_smoke"
        else:
            category = "normal"

        destination = OUTPUT / split / category
        destination.mkdir(parents=True, exist_ok=True)

        shutil.copy2(image, destination / image.name)
        counts[category] += 1

    print(f"\n{split.upper()} folders created:")
    for category in categories:
        print(f"{category}: {counts[category]}")

print("\nCNN CLASSIFICATION DATASET CREATED!")
print("Location:", OUTPUT)
