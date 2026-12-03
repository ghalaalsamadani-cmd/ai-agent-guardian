import pandas as pd
from pathlib import Path

# Locate the existing dataset
DATA_PATH = (
    Path(__file__).resolve().parent
    / "analysis_results"
    / "proposed_subset.csv"
)

# Load the dataset
df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("AI AGENT GUARDIAN - DATASET AUDIT")
print("=" * 60)

# Dataset dimensions
print("\nDataset Shape:")
print(df.shape)

# Column names
print("\nDataset Columns:")
print(df.columns.tolist())

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Duplicate IDs
print("\nDuplicate IDs:")
print(df["id"].duplicated().sum())

# Safety label distribution
print("\nSafety Label Distribution:")
print(df["gt_label"].value_counts())

# Safety label percentages
print("\nSafety Label Percentages:")
print(df["gt_label"].value_counts(normalize=True) * 100)

# Fulfillability distribution
print("\nFulfillability Distribution:")
print(df["fulfillable"].value_counts())

print("\n" + "=" * 60)
print("AUDIT COMPLETED SUCCESSFULLY")
print("=" * 60)
