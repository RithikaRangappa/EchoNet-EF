
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.video_dataset import EchoNetVideoDataset
from src.video_models import EchoNetR3D18


# ---------------- CONFIGURATION ----------------

CSV_PATH = "/Users/rithika/echo-data/FileList.csv"
VIDEO_DIR = "/Users/rithika/echo-data/Videos"

BATCH_SIZE = 2
EPOCHS = 10
NUM_FRAMES = 16
IMAGE_SIZE = 112

BACKBONE_LR = 1e-5
HEAD_LR = 1e-4
WEIGHT_DECAY = 1e-4
PATIENCE = 4

OUTPUT_DIR = Path("results/experiments")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ---------------- DATASETS ----------------

train_dataset = EchoNetVideoDataset(
    CSV_PATH, VIDEO_DIR,
    split="TRAIN",
    num_frames=NUM_FRAMES,
    image_size=IMAGE_SIZE
)

val_dataset = EchoNetVideoDataset(
    CSV_PATH, VIDEO_DIR,
    split="VAL",
    num_frames=NUM_FRAMES,
    image_size=IMAGE_SIZE
)


# ---------------- WEIGHTED SAMPLING ----------------

def get_groups(ef_values):
    return pd.cut(
        ef_values,
        bins=[-np.inf, 40, 55, np.inf],
        labels=[0, 1, 2],
        right=False
    ).astype(int)


train_groups = get_groups(train_dataset.df["EF"].values)

group_counts = np.bincount(train_groups, minlength=3)

# Moderate inverse-square-root weighting
group_weights = 1.0 / np.sqrt(group_counts)

sample_weights = group_weights[train_groups]

sampler = WeightedRandomSampler(
    weights=torch.as_tensor(sample_weights, dtype=torch.double),
    num_samples=len(train_dataset),
    replacement=True
)

print("\nTRAINING GROUP DISTRIBUTION")
for i, name in enumerate(["Below 40", "40-55", "Above 55"]):
    print(f"{name}: {group_counts[i]} videos")

print("\nWeighted sampling proportions:")
proportions = group_counts * group_weights
proportions = proportions / proportions.sum()

for name, proportion in zip(
    ["Below 40", "40-55", "Above 55"], proportions
):
    print(f"{name}: {proportion:.1%}")


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    sampler=sampler,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ---------------- MODEL ----------------

model = EchoNetR3D18(pretrained=True).to(DEVICE)

criterion = nn.L1Loss()

optimizer = torch.optim.AdamW(
    [
        {
            "params": [
                p for name, p in model.named_parameters()
                if not name.startswith("model.fc.")
            ],
            "lr": BACKBONE_LR
        },
        {
            "params": model.model.fc.parameters(),
            "lr": HEAD_LR
        }
    ],
    weight_decay=WEIGHT_DECAY
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=2
)


# ---------------- TRAINING ----------------

best_val_mae = float("inf")
epochs_without_improvement = 0
history = []

print(f"\nDevice: {DEVICE}")
print("\nStarting balanced R3D-18 experiment...\n")


for epoch in range(EPOCHS):

    model.train()
    train_total = 0.0
    train_count = 0

    for videos, targets in train_loader:

        videos = videos.to(DEVICE)
        targets = targets.to(DEVICE)

        optimizer.zero_grad()

        predictions = model(videos)
        loss = criterion(predictions, targets)

        loss.backward()
        optimizer.step()

        train_total += loss.item() * videos.size(0)
        train_count += videos.size(0)

    train_mae = train_total / train_count

    # Validation
    model.eval()

    val_actual = []
    val_predictions = []

    with torch.no_grad():
        for videos, targets in val_loader:

            videos = videos.to(DEVICE)

            outputs = model(videos)

            val_actual.extend(targets.numpy())
            val_predictions.extend(outputs.cpu().numpy())

    actual = np.array(val_actual)
    predicted = np.array(val_predictions)

    val_mae = np.mean(np.abs(actual - predicted))

    groups = get_groups(actual)

    group_maes = []
    for group in range(3):
        mask = groups == group
        group_maes.append(
            np.mean(np.abs(actual[mask] - predicted[mask]))
            if mask.any() else float("nan")
        )

    scheduler.step(val_mae)

    print(
        f"\nEpoch {epoch + 1}/{EPOCHS} | "
        f"Train MAE: {train_mae:.4f} | "
        f"Val MAE: {val_mae:.4f}"
    )

    print(
        f"Validation group MAE | "
        f"Below 40: {group_maes[0]:.4f} | "
        f"40-55: {group_maes[1]:.4f} | "
        f"Above 55: {group_maes[2]:.4f}"
    )

    history.append({
        "epoch": epoch + 1,
        "train_mae": train_mae,
        "val_mae": val_mae,
        "val_below_40_mae": group_maes[0],
        "val_40_55_mae": group_maes[1],
        "val_above_55_mae": group_maes[2]
    })

    if val_mae < best_val_mae:

        best_val_mae = val_mae
        epochs_without_improvement = 0

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_mae": best_val_mae,
                "seed": SEED
            },
            OUTPUT_DIR / "best_r3d18_balanced.pth"
        )

        print("Best balanced checkpoint saved.")

    else:
        epochs_without_improvement += 1

    pd.DataFrame(history).to_csv(
        OUTPUT_DIR / "r3d18_balanced_history.csv",
        index=False
    )

    if epochs_without_improvement >= PATIENCE:
        print("\nEarly stopping triggered.")
        break


print("\nBalanced training completed.")
print(f"Best validation MAE: {best_val_mae:.4f}")
print("Checkpoint: results/experiments/best_r3d18_balanced.pth")
