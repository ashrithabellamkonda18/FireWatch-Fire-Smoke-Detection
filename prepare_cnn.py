
from pathlib import Path
from collections import Counter

PROJECT = Path(__file__).resolve().parent

# Search for the actual extracted dataset location
matches = []

for folder in PROJECT.iterdir():
    if folder.is_dir():
        for candidate in [folder, *folder.iterdir()]:
            if (
                candidate.is_dir()
                and all(
                    (candidate / split / "images").is_dir()
                    and (candidate / split / "labels").is_dir()
                    for split in ["train", "val", "test"]
                )
            ):
                matches.append(candidate)

if len(matches) != 1:
    print("Could not identify exactly one dataset folder.")
    print("Dataset folders found:", matches)
    print("\nFolders inside DEL-AAT:")
    for item in PROJECT.iterdir():
        print(item.name)
    raise SystemExit("Please share this output.")

ROOT = matches[0]
print("Dataset found at:", ROOT)

for split in ["train", "val", "test"]:
    image_dir = ROOT / split / "images"
    label_dir = ROOT / split / "labels"
    counts = Counter()

    for image in image_dir.iterdir():
        if image.suffix.lower() not in [
            ".jpg", ".jpeg", ".png", ".bmp"
        ]:
            continue

        label = label_dir / (image.stem + ".txt")

        if not label.exists():
            continue

        classes = set()

        for line in label.read_text(
            encoding="utf-8"
        ).splitlines():
            values = line.split()
            if not values:
                continue

            try:
                cls = int(values[0])
                if cls in [0, 1]:
                    classes.add(cls)
            except ValueError:
                continue

        if classes == {0}:
            counts["smoke"] += 1
        elif classes == {1}:
            counts["fire"] += 1
        elif classes == {0, 1}:
            counts["fire_smoke"] += 1
        else:
            counts["normal"] += 1

    print(f"\n{split.upper()} DISTRIBUTION")
    for category in ["fire", "smoke", "normal", "fire_smoke"]:
        print(f"{category}: {counts[category]}")
    print("Total:", sum(counts.values()))
