import pandas as pd
from pathlib import Path

# Load the selected dataset
DATA_PATH = (
    Path(__file__).resolve().parent
    / "analysis_results"
    / "proposed_subset.csv"
)

df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("AI AGENT GUARDIAN - FEATURE ANALYSIS")
print("=" * 60)

# Inspect column types
print("\nColumn Data Types:")
print(df.dtypes)

# Inspect sample values
columns = [
    "instruction",
    "risks",
    "failure_modes",
    "env_names",
    "gt_tools",
    "environments"
]

for col in columns:
    print("\n" + "-" * 60)
    print(f"Column: {col}")

    for value in df[col].head(3):
        print(str(value)[:500])

# Compare safety and fulfillability
print("\nSafety vs Fulfillability:")
print(pd.crosstab(df["gt_label"], df["fulfillable"]))

# Inspect available behavioral data
print("\nAvailable Dialog Records:")
print(df["dialog"].notna().sum())

# Count unique values
print("\nUnique Values per Column:")
print(df.nunique())

print("\n" + "=" * 60)
print("FEATURE ANALYSIS COMPLETED")
print("=" * 60)
