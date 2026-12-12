
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ---------------- CONFIGURATION ----------------

FILES = {
    "ResNet-18": "results/experiments/resnet18_test_predictions.csv",
    "Original R3D-18": "results/experiments/r3d18_test_predictions.csv",
    "Balanced R3D-18": "results/experiments/r3d18_balanced_test_predictions.csv"
}

OUTPUT_DIR = Path("results/experiments")
PLOT_DIR = Path("results/plots")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------- LOAD AND VALIDATE DATA ----------------

predictions = {}

for model_name, file_path in FILES.items():

    df = pd.read_csv(file_path)

    required = {"Actual_EF", "Predicted_EF"}

    if not required.issubset(df.columns):
        raise ValueError(
            f"{file_path} must contain {required}"
        )

    if df[list(required)].isnull().any().any():
        raise ValueError(f"Missing values found in {file_path}")

    predictions[model_name] = df

    print(f"{model_name}: {len(df)} predictions loaded")


# Ensure predictions refer to the same test videos in the same order
reference = predictions["ResNet-18"]["Actual_EF"].to_numpy()

for model_name, df in predictions.items():

    actual = df["Actual_EF"].to_numpy()

    if len(actual) != len(reference):
        raise ValueError(
            f"Different test sample count for {model_name}"
        )

    if not np.allclose(actual, reference, atol=1e-5):
        raise ValueError(
            f"Test sample order or actual EF values differ for {model_name}"
        )

print("\nAll three models use the same test samples.")


# ---------------- OVERALL COMPARISON ----------------

overall_results = []

for model_name, df in predictions.items():

    actual = df["Actual_EF"].to_numpy()
    predicted = df["Predicted_EF"].to_numpy()

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted)
    bias = np.mean(predicted - actual)

    overall_results.append({
        "Model": model_name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "Mean_Bias": bias
    })


overall_df = pd.DataFrame(overall_results)

print("\nOVERALL TEST COMPARISON")
print("-" * 65)
print(overall_df.round(4).to_string(index=False))

overall_df.to_csv(
    OUTPUT_DIR / "three_model_test_comparison.csv",
    index=False
)


# ---------------- EF GROUP COMPARISON ----------------

group_results = []

for model_name, df in predictions.items():

    actual = df["Actual_EF"].to_numpy()
    predicted = df["Predicted_EF"].to_numpy()

    groups = pd.cut(
        actual,
        bins=[-np.inf, 40, 55, np.inf],
        labels=["Below 40", "40-55", "Above 55"],
        right=False
    )

    errors = predicted - actual

    for group in ["Below 40", "40-55", "Above 55"]:

        mask = np.asarray(groups == group)

        group_actual = actual[mask]
        group_predicted = predicted[mask]
        group_errors = errors[mask]

        group_results.append({
            "Model": model_name,
            "EF_Group": group,
            "Count": len(group_actual),
            "MAE": mean_absolute_error(
                group_actual, group_predicted
            ),
            "RMSE": np.sqrt(
                mean_squared_error(
                    group_actual, group_predicted
                )
            ),
            "Mean_Bias": group_errors.mean()
        })


group_df = pd.DataFrame(group_results)

print("\nEF GROUP TEST COMPARISON")
print("-" * 65)

for metric in ["MAE", "RMSE", "Mean_Bias"]:

    print(f"\n{metric}")

    table = group_df.pivot(
        index="EF_Group",
        columns="Model",
        values=metric
    )

    print(table.round(4).to_string())


group_df.to_csv(
    OUTPUT_DIR / "three_model_ef_group_comparison.csv",
    index=False
)


# ---------------- GROUP MAE VISUALIZATION ----------------

pivot = group_df.pivot(
    index="EF_Group",
    columns="Model",
    values="MAE"
)

ax = pivot.plot(
    kind="bar",
    figsize=(10, 6),
    width=0.8
)

ax.set_title("Test MAE by EF Group: Model Comparison")
ax.set_xlabel("Actual EF Group")
ax.set_ylabel("Mean Absolute Error")
ax.legend(title="Model")
ax.grid(axis="y", alpha=0.3)

plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    PLOT_DIR / "three_model_ef_group_comparison.png",
    dpi=300
)

plt.close()


# ---------------- OVERALL MAE VISUALIZATION ----------------

plt.figure(figsize=(9, 5))

plt.bar(
    overall_df["Model"],
    overall_df["MAE"]
)

plt.ylabel("Test MAE")
plt.title("Overall Test MAE Comparison")
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    PLOT_DIR / "three_model_overall_comparison.png",
    dpi=300
)

plt.close()


# ---------------- FINAL SUMMARY ----------------

best_model = overall_df.loc[
    overall_df["MAE"].idxmin()
]

print("\nBEST MODEL BY TEST MAE")
print("-" * 45)
print("Model:", best_model["Model"])
print(f"MAE: {best_model['MAE']:.4f}")
print(f"RMSE: {best_model['RMSE']:.4f}")
print(f"R²: {best_model['R2']:.4f}")

print("\nAll comparison files saved successfully.")
