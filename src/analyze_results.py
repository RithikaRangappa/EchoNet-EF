
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

INPUT_FILE = "results/experiments/resnet18_test_predictions.csv"

RESULTS_DIR = Path("results/experiments")
PLOTS_DIR = Path("results/plots")

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# LOAD PREDICTIONS
# --------------------------------------------------

df = pd.read_csv(INPUT_FILE)

required_columns = {"Actual_EF", "Predicted_EF"}

if not required_columns.issubset(df.columns):
    raise ValueError(
        f"Input file must contain: {required_columns}"
    )

if df[list(required_columns)].isnull().any().any():
    raise ValueError("Missing values found in predictions.")

if not np.isfinite(
    df[["Actual_EF", "Predicted_EF"]].to_numpy()
).all():
    raise ValueError("Non-finite values found in predictions.")


# --------------------------------------------------
# CALCULATE ERRORS
# --------------------------------------------------

df["Error"] = df["Predicted_EF"] - df["Actual_EF"]

df["Absolute_Error"] = df["Error"].abs()

df["Squared_Error"] = df["Error"] ** 2


# --------------------------------------------------
# OVERALL PERFORMANCE
# --------------------------------------------------

mae = df["Absolute_Error"].mean()

rmse = np.sqrt(df["Squared_Error"].mean())

mean_error = df["Error"].mean()

error_std = df["Error"].std()

print("\n" + "=" * 60)
print("RESNET-18: TEST SET ERROR ANALYSIS")
print("=" * 60)

print(f"\nNumber of test videos: {len(df)}")
print(f"MAE:                 {mae:.4f}")
print(f"RMSE:                {rmse:.4f}")
print(f"Mean prediction bias: {mean_error:.4f}")
print(f"Error standard deviation: {error_std:.4f}")


# --------------------------------------------------
# EF GROUP ANALYSIS
# --------------------------------------------------

df["EF_Group"] = pd.cut(
    df["Actual_EF"],
    bins=[-np.inf, 40, 55, np.inf],
    labels=[
        "Below 40",
        "40-55",
        "Above 55"
    ],
    right=False
)

group_results = df.groupby(
    "EF_Group",
    observed=False
).agg(
    Count=("Actual_EF", "count"),
    MAE=("Absolute_Error", "mean"),
    RMSE=("Squared_Error", lambda x: np.sqrt(x.mean())),
    Mean_Error=("Error", "mean"),
    Mean_Actual_EF=("Actual_EF", "mean"),
    Mean_Predicted_EF=("Predicted_EF", "mean")
)

group_results["Bias_Direction"] = np.where(
    group_results["Mean_Error"] > 0,
    "Overestimation",
    np.where(
        group_results["Mean_Error"] < 0,
        "Underestimation",
        "No bias"
    )
)

print("\n" + "=" * 60)
print("PERFORMANCE BY EF GROUP")
print("=" * 60)

print(group_results.round(3).to_string())


# --------------------------------------------------
# PREDICTION DISTRIBUTION
# --------------------------------------------------

print("\n" + "=" * 60)
print("ACTUAL VS PREDICTED EF DISTRIBUTION")
print("=" * 60)

distribution = df[
    ["Actual_EF", "Predicted_EF"]
].describe()

print(distribution.round(3).to_string())


# --------------------------------------------------
# WORST PREDICTIONS
# --------------------------------------------------

worst_predictions = df.nlargest(
    20,
    "Absolute_Error"
)[
    [
        "Actual_EF",
        "Predicted_EF",
        "Error",
        "Absolute_Error",
        "EF_Group"
    ]
]

print("\n" + "=" * 60)
print("20 LARGEST PREDICTION ERRORS")
print("=" * 60)

print(worst_predictions.round(3).to_string(index=False))


# --------------------------------------------------
# ERROR DISTRIBUTION HISTOGRAM
# --------------------------------------------------

plt.figure(figsize=(9, 6))

plt.hist(
    df["Error"],
    bins=40,
    edgecolor="black"
)

plt.axvline(
    0,
    linestyle="--",
    linewidth=2,
    label="Perfect prediction"
)

plt.axvline(
    mean_error,
    linestyle=":",
    linewidth=2,
    label=f"Mean error: {mean_error:.2f}"
)

plt.xlabel("Prediction Error (Predicted - Actual EF)")
plt.ylabel("Number of Videos")

plt.title("ResNet-18 Prediction Error Distribution")

plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "resnet18_error_distribution.png",
    dpi=300
)

plt.show()


# --------------------------------------------------
# MAE BY EF GROUP
# --------------------------------------------------

plt.figure(figsize=(8, 5))

group_results["MAE"].plot(
    kind="bar",
    edgecolor="black"
)

plt.ylabel("Mean Absolute Error (EF percentage points)")
plt.xlabel("Actual EF Group")

plt.title("ResNet-18 Performance Across EF Groups")

plt.xticks(rotation=0)
plt.grid(axis="y", alpha=0.2)
plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "resnet18_group_mae.png",
    dpi=300
)

plt.show()


# --------------------------------------------------
# PREDICTION BIAS BY EF GROUP
# --------------------------------------------------

plt.figure(figsize=(8, 5))

group_results["Mean_Error"].plot(
    kind="bar",
    edgecolor="black"
)

plt.axhline(
    0,
    linestyle="--",
    linewidth=1.5
)

plt.ylabel("Mean Prediction Error")
plt.xlabel("Actual EF Group")

plt.title("ResNet-18 Prediction Bias Across EF Groups")

plt.xticks(rotation=0)
plt.grid(axis="y", alpha=0.2)
plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "resnet18_group_bias.png",
    dpi=300
)

plt.show()


# --------------------------------------------------
# SAVE REPORTS
# --------------------------------------------------

group_results.to_csv(
    RESULTS_DIR / "resnet18_ef_group_analysis.csv"
)

worst_predictions.to_csv(
    RESULTS_DIR / "resnet18_worst_predictions.csv",
    index=False
)

df.to_csv(
    RESULTS_DIR / "resnet18_detailed_predictions.csv",
    index=False
)

distribution.to_csv(
    RESULTS_DIR / "resnet18_prediction_distribution.csv"
)


# --------------------------------------------------
# FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 60)
print("ANALYSIS COMPLETE")
print("=" * 60)

print("\nSaved reports:")
print("- resnet18_ef_group_analysis.csv")
print("- resnet18_worst_predictions.csv")
print("- resnet18_detailed_predictions.csv")
print("- resnet18_prediction_distribution.csv")

print("\nSaved plots:")
print("- resnet18_error_distribution.png")
print("- resnet18_group_mae.png")
print("- resnet18_group_bias.png")

print("\nAll analysis completed successfully!")
