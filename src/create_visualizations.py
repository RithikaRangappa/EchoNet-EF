
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ---------------- CONFIGURATION ----------------

EXPERIMENTS = Path("results/experiments")
PLOTS = Path("results/plots")

PLOTS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.figsize": (9, 6),
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 11,
    "figure.dpi": 120
})


# ---------------- 1. R3D-18 TRAINING CURVES ----------------

original = pd.read_csv(
    EXPERIMENTS / "r3d18_training_history.csv"
)

balanced = pd.read_csv(
    EXPERIMENTS / "r3d18_balanced_history.csv"
)

plt.figure()

plt.plot(
    original["epoch"],
    original["train_mae"],
    marker="o",
    label="Training MAE"
)

plt.plot(
    original["epoch"],
    original["val_mae"],
    marker="o",
    label="Validation MAE"
)

plt.axvline(
    original.loc[original["val_mae"].idxmin(), "epoch"],
    linestyle="--",
    label="Best checkpoint"
)

plt.xlabel("Epoch")
plt.ylabel("MAE (EF percentage points)")
plt.title("Original R3D-18 Training History")
plt.xticks(original["epoch"])
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    PLOTS / "r3d18_training_curves.png",
    dpi=300
)
plt.close()


# Balanced training curves
plt.figure()

plt.plot(
    balanced["epoch"],
    balanced["train_mae"],
    marker="o",
    label="Training MAE"
)

plt.plot(
    balanced["epoch"],
    balanced["val_mae"],
    marker="o",
    label="Validation MAE"
)

plt.axvline(
    balanced.loc[balanced["val_mae"].idxmin(), "epoch"],
    linestyle="--",
    label="Best checkpoint"
)

plt.xlabel("Epoch")
plt.ylabel("MAE (EF percentage points)")
plt.title("Balanced R3D-18 Training History")
plt.xticks(balanced["epoch"])
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    PLOTS / "r3d18_balanced_training_curves.png",
    dpi=300
)
plt.close()


# ---------------- 2. THREE-MODEL MAE COMPARISON ----------------

overall = pd.read_csv(
    EXPERIMENTS / "three_model_test_comparison.csv"
)

metrics = ["MAE", "RMSE"]

for metric in metrics:

    plt.figure(figsize=(9, 5))

    plt.bar(
        overall["Model"],
        overall[metric]
    )

    plt.ylabel(f"Test {metric}")
    plt.title(f"Model Comparison — {metric}")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        PLOTS / f"three_model_{metric.lower()}_comparison.png",
        dpi=300
    )

    plt.close()


# ---------------- 3. EF GROUP COMPARISON ----------------

groups = pd.read_csv(
    EXPERIMENTS / "three_model_ef_group_comparison.csv"
)

pivot = groups.pivot(
    index="EF_Group",
    columns="Model",
    values="MAE"
)

ax = pivot.plot(
    kind="bar",
    figsize=(10, 6),
    width=0.8
)

ax.set_title("Test MAE Across EF Groups")
ax.set_xlabel("Actual EF Group")
ax.set_ylabel("Mean Absolute Error")
ax.grid(axis="y", alpha=0.3)
ax.legend(title="Model")

plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    PLOTS / "three_model_ef_group_comparison.png",
    dpi=300
)

plt.close()


# ---------------- 4. BALANCED R3D-18 PREDICTION ANALYSIS ----------------

predictions = pd.read_csv(
    EXPERIMENTS / "r3d18_balanced_test_predictions.csv"
)

actual = predictions["Actual_EF"]
predicted = predictions["Predicted_EF"]

errors = predicted - actual

# Actual vs predicted
plt.figure(figsize=(8, 7))

plt.scatter(
    actual,
    predicted,
    alpha=0.45
)

minimum = min(actual.min(), predicted.min())
maximum = max(actual.max(), predicted.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--",
    label="Perfect prediction"
)

plt.xlabel("Actual EF")
plt.ylabel("Predicted EF")
plt.title("Balanced R3D-18: Actual vs Predicted EF")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    PLOTS / "balanced_r3d18_actual_vs_predicted.png",
    dpi=300
)

plt.close()


# Residual distribution
plt.figure(figsize=(8, 5))

plt.hist(
    errors,
    bins=40,
    edgecolor="black",
    alpha=0.8
)

plt.axvline(
    0,
    linestyle="--",
    label="Zero error"
)

plt.xlabel("Prediction Error (Predicted - Actual)")
plt.ylabel("Number of Videos")
plt.title("Balanced R3D-18: Error Distribution")
plt.legend()
plt.tight_layout()

plt.savefig(
    PLOTS / "balanced_r3d18_error_distribution.png",
    dpi=300
)

plt.close()


# ---------------- 5. LOW-EF ERROR ANALYSIS ----------------

low_ef = predictions[actual < 40]

plt.figure(figsize=(8, 5))

plt.scatter(
    low_ef["Actual_EF"],
    low_ef["Predicted_EF"],
    alpha=0.6
)

minimum = min(
    low_ef["Actual_EF"].min(),
    low_ef["Predicted_EF"].min()
)

maximum = max(
    low_ef["Actual_EF"].max(),
    low_ef["Predicted_EF"].max()
)

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--",
    label="Perfect prediction"
)

plt.xlabel("Actual EF")
plt.ylabel("Predicted EF")
plt.title("Balanced R3D-18: Reduced EF Cases")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    PLOTS / "balanced_r3d18_low_ef_analysis.png",
    dpi=300
)

plt.close()


# ---------------- COMPLETE ----------------

print("\nVISUALIZATION GENERATION COMPLETE")
print("-" * 45)

for file in sorted(PLOTS.glob("*.png")):
    print(file)

print("\nAll visualizations saved successfully.")
