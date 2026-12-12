
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
import numpy as np

from src.dataset import EchoNetDataset
from src.models import EchoNetResNet18


# Configuration
CSV_PATH = "/Users/rithika/echo-data/FileList.csv"
VIDEO_DIR = "/Users/rithika/echo-data/Videos"

BATCH_SIZE = 16
EPOCHS = 10
LEARNING_RATE = 1e-4
NUM_WORKERS = 0

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

torch.manual_seed(42)


def evaluate(model, loader, criterion):
    model.eval()
    total_loss = 0
    predictions = []
    actuals = []

    with torch.no_grad():
        for images, ef in loader:
            images = images.to(DEVICE)
            ef = ef.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, ef)

            total_loss += loss.item() * images.size(0)

            predictions.extend(outputs.cpu().numpy())
            actuals.extend(ef.cpu().numpy())

    mae = np.mean(np.abs(np.array(predictions) - np.array(actuals)))

    return total_loss / len(loader.dataset), mae


def main():

    print("Using device:", DEVICE)

    train_dataset = EchoNetDataset(
        CSV_PATH, VIDEO_DIR, split="TRAIN", num_frames=1
    )

    val_dataset = EchoNetDataset(
        CSV_PATH, VIDEO_DIR, split="VAL", num_frames=1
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

    model = EchoNetResNet18(pretrained=True).to(DEVICE)

    criterion = nn.L1Loss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE
    )

    best_val_mae = float("inf")

    checkpoint_dir = Path("results/experiments")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(EPOCHS):

        model.train()
        running_loss = 0

        for batch_idx, (images, ef) in enumerate(train_loader):

            images = images.to(DEVICE)
            ef = ef.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, ef)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)

            if (batch_idx + 1) % 50 == 0:
                print(
                    f"Epoch {epoch + 1}/{EPOCHS} | "
                    f"Batch {batch_idx + 1}/{len(train_loader)} | "
                    f"Loss: {loss.item():.4f}"
                )

        train_loss = running_loss / len(train_dataset)

        val_loss, val_mae = evaluate(
            model, val_loader, criterion
        )

        print(f"\nEpoch {epoch + 1}/{EPOCHS}")
        print(f"Training MAE: {train_loss:.4f}")
        print(f"Validation MAE: {val_mae:.4f}")
        print("-" * 40)

        if val_mae < best_val_mae:
            best_val_mae = val_mae

            torch.save(
                model.state_dict(),
                checkpoint_dir / "best_resnet18.pth"
            )

            print("Best model checkpoint saved!")

    print("\nTraining complete!")
    print("Best validation MAE:", best_val_mae)


if __name__ == "__main__":
    main()
