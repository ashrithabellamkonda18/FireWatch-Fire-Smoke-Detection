
from pathlib import Path
import copy
import json
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms, models
from torchvision.models import ResNet18_Weights

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support
)

# =====================================
# 1. CONFIGURATION
# =====================================

PROJECT = Path(__file__).resolve().parent
DATA = PROJECT / "classification_data"
OUTPUT = PROJECT / "cnn_output"

OUTPUT.mkdir(exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE = 16
EPOCHS = 10
IMAGE_SIZE = 224
LEARNING_RATE = 0.0001
PATIENCE = 3

print("=" * 55)
print("FIREWATCH CNN TRAINING")
print("=" * 55)

print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
    torch.cuda.empty_cache()

# =====================================
# 2. IMAGE TRANSFORMS
# =====================================

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(
        brightness=0.15,
        contrast=0.15
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# =====================================
# 3. LOAD DATASETS
# =====================================

print("\nLoading datasets...", flush=True)

train_data = datasets.ImageFolder(
    DATA / "train",
    transform=train_transform
)

val_data = datasets.ImageFolder(
    DATA / "val",
    transform=eval_transform
)

test_data = datasets.ImageFolder(
    DATA / "test",
    transform=eval_transform
)

class_names = train_data.classes
num_classes = len(class_names)

assert val_data.classes == class_names
assert test_data.classes == class_names

print("\nClasses:", class_names)
print("Training images:", len(train_data))
print("Validation images:", len(val_data))
print("Test images:", len(test_data))

# =====================================
# 4. BALANCED SAMPLING
# =====================================

print("\nPreparing balanced sampler...", flush=True)

class_counts = torch.bincount(
    torch.tensor(train_data.targets),
    minlength=num_classes
)

class_weights = 1.0 / class_counts.float()

sample_weights = [
    class_weights[label].item()
    for label in train_data.targets
]

sampler = WeightedRandomSampler(
    sample_weights,
    num_samples=len(sample_weights),
    replacement=True
)

# =====================================
# 5. DATA LOADERS
# =====================================

train_loader = DataLoader(
    train_data,
    batch_size=BATCH_SIZE,
    sampler=sampler,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)

val_loader = DataLoader(
    val_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)

test_loader = DataLoader(
    test_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)

print("Training batches:", len(train_loader))
print("Validation batches:", len(val_loader))
print("Test batches:", len(test_loader))

# =====================================
# 6. LOAD PRETRAINED RESNET18
# =====================================

print("\nLoading ResNet18...", flush=True)

weights = ResNet18_Weights.DEFAULT
model = models.resnet18(weights=weights)

model.fc = nn.Linear(
    model.fc.in_features,
    num_classes
)

model = model.to(DEVICE)

print("ResNet18 loaded successfully!", flush=True)

# =====================================
# 7. LOSS AND OPTIMIZER
# =====================================

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.0001
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=2
)

# =====================================
# 8. TRAIN / VALIDATION FUNCTION
# =====================================

def run_epoch(loader, training=False):

    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    all_labels = []
    all_predictions = []

    phase = "TRAIN" if training else "VALIDATION"

    for batch_idx, (images, labels) in enumerate(loader):

        if batch_idx % 50 == 0:
            print(
                f"{phase}: batch {batch_idx + 1}/{len(loader)}",
                flush=True
            )

        images = images.to(
            DEVICE,
            non_blocking=True
        )

        labels = labels.to(
            DEVICE,
            non_blocking=True
        )

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):

            outputs = model(images)

            loss = criterion(outputs, labels)

            if training:
                loss.backward()
                optimizer.step()

        predictions = outputs.argmax(dim=1)

        total_loss += loss.item() * images.size(0)

        all_labels.extend(labels.cpu().tolist())

        all_predictions.extend(
            predictions.detach().cpu().tolist()
        )

    average_loss = total_loss / len(loader.dataset)

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    macro_f1 = precision_recall_fscore_support(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )[2]

    return average_loss, accuracy, macro_f1

# =====================================
# 9. TRAINING
# =====================================

best_f1 = -1
best_model = None
no_improvement = 0

start_time = time.time()

history = []

for epoch in range(EPOCHS):

    print("\n" + "=" * 55)
    print(f"EPOCH {epoch + 1}/{EPOCHS}")
    print("=" * 55)

    train_loss, train_acc, train_f1 = run_epoch(
        train_loader,
        training=True
    )

    val_loss, val_acc, val_f1 = run_epoch(
        val_loader,
        training=False
    )

    scheduler.step(val_f1)

    print("\nEPOCH RESULTS")
    print(f"Training loss: {train_loss:.4f}")
    print(f"Training accuracy: {train_acc * 100:.2f}%")
    print(f"Training macro F1: {train_f1 * 100:.2f}%")

    print(f"Validation loss: {val_loss:.4f}")
    print(f"Validation accuracy: {val_acc * 100:.2f}%")
    print(f"Validation macro F1: {val_f1 * 100:.2f}%")

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_accuracy": train_acc,
        "validation_loss": val_loss,
        "validation_accuracy": val_acc,
        "validation_macro_f1": val_f1
    })

    if val_f1 > best_f1:

        best_f1 = val_f1

        best_model = copy.deepcopy(
            model.state_dict()
        )

        torch.save({
            "model_state_dict": best_model,
            "class_names": class_names,
            "image_size": IMAGE_SIZE
        }, OUTPUT / "best_cnn.pth")

        no_improvement = 0

        print("\nBEST MODEL SAVED!", flush=True)

    else:
        no_improvement += 1
        print("No validation improvement.")

    if no_improvement >= PATIENCE:
        print("\nEarly stopping activated.")
        break

# =====================================
# 10. SAVE TRAINING HISTORY
# =====================================

with open(
    OUTPUT / "training_history.json",
    "w"
) as file:

    json.dump(history, file, indent=4)

elapsed = (time.time() - start_time) / 60

print("\nTraining completed!")
print(f"Training time: {elapsed:.2f} minutes")

# =====================================
# 11. LOAD BEST MODEL
# =====================================

print("\nLoading best CNN...", flush=True)

checkpoint = torch.load(
    OUTPUT / "best_cnn.pth",
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

# =====================================
# 12. FINAL TEST EVALUATION
# =====================================

print("\nEvaluating untouched test set...", flush=True)

true_labels = []
predicted_labels = []

with torch.inference_mode():

    for batch_idx, (images, labels) in enumerate(test_loader):

        if batch_idx % 50 == 0:
            print(
                f"TEST: batch {batch_idx + 1}/{len(test_loader)}",
                flush=True
            )

        images = images.to(
            DEVICE,
            non_blocking=True
        )

        outputs = model(images)

        predictions = outputs.argmax(dim=1)

        true_labels.extend(labels.tolist())

        predicted_labels.extend(
            predictions.cpu().tolist()
        )

# =====================================
# 13. FINAL METRICS
# =====================================

accuracy = accuracy_score(
    true_labels,
    predicted_labels
)

precision, recall, f1, _ = precision_recall_fscore_support(
    true_labels,
    predicted_labels,
    average="macro",
    zero_division=0
)

matrix = confusion_matrix(
    true_labels,
    predicted_labels
)

print("\n")
print("=" * 55)
print("FIREWATCH CNN FINAL TEST RESULTS")
print("=" * 55)

print(f"Test accuracy: {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall: {recall * 100:.2f}%")
print(f"Macro F1-score: {f1 * 100:.2f}%")

print("\nCLASSIFICATION REPORT")

print(classification_report(
    true_labels,
    predicted_labels,
    target_names=class_names,
    zero_division=0
))

print("CONFUSION MATRIX")
print(matrix)

# =====================================
# 14. SAVE RESULTS
# =====================================

results = {
    "test_accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "macro_f1": f1,
    "class_names": class_names,
    "confusion_matrix": matrix.tolist()
}

with open(
    OUTPUT / "test_results.json",
    "w"
) as file:

    json.dump(results, file, indent=4)

print("\nBest model: cnn_output/best_cnn.pth")
print("Training history: cnn_output/training_history.json")
print("Test metrics: cnn_output/test_results.json")

print("\nFIREWATCH CNN FINISHED SUCCESSFULLY!")
