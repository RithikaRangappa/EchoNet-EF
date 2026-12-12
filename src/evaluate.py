
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from pathlib import Path

from src.dataset import EchoNetDataset
from src.models import EchoNetResNet18


CSV_PATH = "/Users/rithika/echo-data/FileList.csv"
VIDEO_DIR = "/Users/rithika/echo-data/Videos"
CHECKPOINT_PATH = "results/experiments/best_resnet18.pth"

BATCH_SIZE = 16

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)


def main():

    print("Using device:", DEVICE)

    # Load untouched TEST dataset
    test_dataset = EchoNetDataset(
        CSV_PATH,
        VIDEO_DIR,
        split="TEST",
        num_frames=1
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    # Load best trained model
    model = EchoNetResNet18(pretrained=False).to(DEVICE)

    model.load_state_dict(
        torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=True)
    )

    model.eval()

    predictions = []
    actuals = []

    print("\nEvaluating model...")

    with torch.no_grad():

        for batch_idx, (images, ef) in enumerate(test_loader):

            images = images.to(DEVICE)

            outputs = model(images)

            predictions.extend(outputs.cpu().numpy())
            actuals.extend(ef.numpy())

            if (batch_idx + 1) % 25 == 0:
                print(
                    f"Processed {batch_idx + 1}/{len(test_loader)} batches"
                )

    predictions = np.array(predictions)
    actuals = np.array(actuals)

    # Calculate evaluation metrics
    mae = mean_absolute_error(actuals, predictions)
    rmse = np.sqrt(mean_squared_error(actuals, predictions))
    r2 = r2_score(actuals, predictions)

    print("\nTEST RESULTS")
    print("-" * 35)
    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R²:   {r2:.4f}")

    # Save predictions
    results_dir = Path("results/experiments")
    results_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame({
        "Actual_EF": actuals,
        "Predicted_EF": predictions,
        "Absolute_Error": np.abs(actuals - predictions)
    }).to_csv(results_dir / "resnet18_test_predictions.csv", index=False)

    # Actual vs predicted plot
    plt.figure(figsize=(7, 7))
    plt.scatter(actuals, predictions, alpha=0.5)

    min_value = min(actuals.min(), predictions.min())
    max_value = max(actuals.max(), predictions.max())

    plt.plot(
        [min_value, max_value],
        [min_value, max_value],
        linestyle="--"
    )

    plt.xlabel("Actual EF (%)")
    plt.ylabel("Predicted EF (%)")
    plt.title("ResNet-18: Actual vs Predicted EF")
    plt.tight_layout()

    plt.savefig(
        "results/plots/resnet18_actual_vs_predicted.png",
        dpi=300
    )

    plt.show()

    print("\nPredictions saved.")
    print("Plot saved.")


if __name__ == "__main__":
    main()
