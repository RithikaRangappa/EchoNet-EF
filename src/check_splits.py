
import pandas as pd
from pathlib import Path

# Dataset location
CSV_FILE = Path("/Users/rithika/echo-data/FileList.csv")

df = pd.read_csv(CSV_FILE)

# Check required columns
required = {"FileName", "EF", "Split"}
missing = required - set(df.columns)

if missing:
    raise ValueError(f"Missing columns: {missing}")

# Basic split counts
print("\nDATASET SPLIT SUMMARY")
print("=" * 60)

print(
    df.groupby("Split")["FileName"]
    .count()
    .to_string()
)

# Check duplicate filenames
print("\nDUPLICATE FILENAME CHECK")
print("=" * 60)

duplicates = df[df.duplicated("FileName", keep=False)]

print(f"Duplicate filename records: {len(duplicates)}")

if not duplicates.empty:
    print(duplicates[["FileName", "Split"]].to_string(index=False))

# Check whether a filename occurs in multiple splits
split_counts = df.groupby("FileName")["Split"].nunique()

cross_split = split_counts[split_counts > 1]

print(f"Files appearing across multiple splits: {len(cross_split)}")

# EF group distribution
df["EF_Group"] = pd.cut(
    df["EF"],
    bins=[-float("inf"), 40, 55, float("inf")],
    labels=["Below 40", "40-55", "Above 55"],
    right=False
)

print("\nEF DISTRIBUTION BY SPLIT")
print("=" * 60)

summary = df.groupby(
    ["Split", "EF_Group"],
    observed=False
).agg(
    Count=("EF", "count"),
    Mean_EF=("EF", "mean"),
    Std_EF=("EF", "std")
).round(3)

print(summary.to_string())

# Save audit report
output_path = Path("results/experiments/dataset_split_audit.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)

summary.to_csv(output_path)

print("\nAudit saved to:", output_path)
print("\nDataset split audit complete.")
