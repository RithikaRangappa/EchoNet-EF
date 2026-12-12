
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import DataLoader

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
NUM_WORKERS = 0

CHECKPOINT_DIR = Path("results/experiments")
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)


# ---------------- REPRODUCIBILITY ----------------

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.backends.mps.is_available():
    torch.mps.manual_seed(SEED)


# ---------------- DATA ----------------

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

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS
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
print(f"Training videos: {len(train_dataset)}")
print(f"Validation videos: {len(val_dataset)}")
print("\nStarting R3D-18 temporal training...\n")


for epoch in range(EPOCHS):

    # Training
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
    val_total = 0.0
    val_count = 0

    with torch.no_grad():

        for videos, targets in val_loader:

            videos = videos.to(DEVICE)
            targets = targets.to(DEVICE)

            predictions = model(videos)
            loss = criterion(predictions, targets)

            val_total += loss.item() * videos.size(0)
            val_count += videos.size(0)

    val_mae = val_total / val_count

    scheduler.step(val_mae)

    current_backbone_lr = optimizer.param_groups[0]["lr"]
    current_head_lr = optimizer.param_groups[1]["lr"]

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Train MAE: {train_mae:.4f} | "
        f"Val MAE: {val_mae:.4f} | "
        f"Backbone LR: {current_backbone_lr:.2e} | "
        f"Head LR: {current_head_lr:.2e}"
    )

    history.append({
        "epoch": epoch + 1,
        "train_mae": train_mae,
        "val_mae": val_mae,
        "backbone_lr": current_backbone_lr,
        "head_lr": current_head_lr
    })

    # Save best model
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
            CHECKPOINT_DIR / "best_r3d18.pth"
        )

        print("  Best checkpoint saved.")

    else:
        epochs_without_improvement += 1

    # Save history after every epoch
    pd.DataFrame(history).to_csv(
        CHECKPOINT_DIR / "r3d18_training_history.csv",
        index=False
    )

    if epochs_without_improvement >= PATIENCE:
        print("\nEarly stopping triggered.")
        break


print("\nTraining completed.")
print(f"Best validation MAE: {best_val_mae:.4f}")
print(f"Checkpoint: {CHECKPOINT_DIR / 'best_r3d18.pth'}")
print(f"History: {CHECKPOINT_DIR / 'r3d18_training_history.csv'}")
