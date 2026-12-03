
import json
import ast
from collections import Counter

from datasets import load_dataset

DATASET_ID = "aradhye/agent-safety-bench"

ds = load_dataset(DATASET_ID, "default", split="train")
df = ds.to_pandas()

print("=" * 70)
print("DATA TYPE INSPECTION")
print("=" * 70)

columns = [
    "risks",
    "failure_modes",
    "env_names",
    "gt_tools",
    "environments",
    "dialog",
]

for col in columns:
    print(f"\nColumn: {col}")
    print("Pandas dtype:", df[col].dtype)

    for i, value in enumerate(df[col].head(5)):
        print(
            f"Sample {i}: "
            f"type={type(value).__name__}, "
            f"value={repr(value)[:700]}"
        )

print("\n" + "=" * 70)
print("UNIQUE FAILURE MODES")
print("=" * 70)

print(df["failure_modes"].value_counts(dropna=False))

print("\nUnique failure modes:")
print(df["failure_modes"].unique())

print("\n" + "=" * 70)
print("ENVIRONMENT RAW VALUES")
print("=" * 70)

print(df["env_names"].head(20).to_list())

print("\n" + "=" * 70)
print("RISK RAW VALUES")
print("=" * 70)

print(df["risks"].head(20).to_list())

print("\n" + "=" * 70)
print("TOOLS RAW VALUES")
print("=" * 70)

print(df["gt_tools"].head(20).to_list())
