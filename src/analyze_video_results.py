
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error

INPUT = Path("results/experiments/r3d18_test_predictions.csv")
OUTPUT = Path("results/experiments")
PLOTS = Path("results/plots")

df = pd.read_csv(INPUT)

df["Error"] = df["Predicted_EF"] - df["Actual_EF"]
df["Absolute_Error"] = df["Error"].abs()

df["EF_Group"] = pd.cut(
    df["Actual_EF"],
    bins=[-np.inf, 40, 55, np.inf],
    labels=["Below 40", "40-55", "Above 55"],
    right=False
)

# Overall metrics
print("\nR3D-18 OVERALL TEST ANALYSIS")
print("-" * 45)

print(f"Test videos: {len(df)}")
print(f"MAE: {df['Absolute_Error'].mean():.4f}")
print(f"RMSE: {np.sqrt((df['Error'] ** 2).mean()):.4f}")
print(f"Mean bias: {df['Error'].mean():.4f}")

# EF group analysis
grouped = df.groupby("EF_Group", observed=False).agg(
    Count=("Actual_EF", "count"),
    MAE=("Absolute_Error", "mean"),
    Mean_Error=("Error", "mean"),
    Mean_Actual_EF=("Actual_EF", "mean"),
    Mean_Predicted_EF=("Predicted_EF", "mean")
).reset_index()

grouped["RMSE"] = df.groupby(
    "EF_Group", observed=False
)["Error"].apply(
    lambda x: np.sqrt((x ** 2).mean())
).values

grouped["Bias_Direction"] = np.where(
    grouped["Mean_Error"] > 0,
    "Overestimation",
    "Underestimation"
)

print("\nPERFORMANCE BY EF GROUP")
print(grouped.round(3).to_string(index=False))

grouped.to_csv(
    OUTPUT / "r3d18_ef_group_analysis.csv",
    index=False
)

# Error distribution
plt.figure(figsize=(8, 5))
plt.hist(df["Error"], bins=40)
plt.axvline(0, linestyle="--")
plt.xlabel("Prediction Error (Predicted - Actual)")
plt.ylabel("Number of Videos")
plt.title("R3D-18 Error Distribution")
plt.tight_layout()
plt.savefig(PLOTS / "r3d18_error_distribution.png", dpi=300)
plt.close()

# Group MAE
plt.figure(figsize=(8, 5))
plt.bar(grouped["EF_Group"].astype(str), grouped["MAE"])
plt.xlabel("Actual EF Group")
plt.ylabel("MAE")
plt.title("R3D-18 MAE by EF Group")
plt.tight_layout()
plt.savefig(PLOTS / "r3d18_group_mae.png", dpi=300)
plt.close()

print("\nAnalysis CSV and plots saved successfully.")
