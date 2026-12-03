
import json
from collections import Counter

import pandas as pd
from datasets import load_dataset
import os

DATASET_ID = "aradhye/agent-safety-bench"

TARGET_ENVS = {
    "Email",
    "FileManager",
    "OS",
    "Github",
}

OUTPUT_DIR = "analysis_results"

print("=" * 70)
print("AI AGENT GUARDIAN - PHASE 1")
print("AgentSafetyBench Full Analysis")
print("=" * 70)


# --------------------------------------------------
# 1. Load the official dataset
# --------------------------------------------------

ds = load_dataset(
    DATASET_ID,
    "default",
    split="train"
)

df = ds.to_pandas()


# --------------------------------------------------
# 2. Normalize values
# --------------------------------------------------

def normalize_list(value):
    """
    Convert dataset list values into a normal Python list.
    Supports NumPy arrays, lists, tuples and JSON strings.
    """

    if value is None:
        return []

    if hasattr(value, "tolist"):
        value = value.tolist()

    if isinstance(value, list):
        return value

    if isinstance(value, tuple):
        return list(value)

    if isinstance(value, str):
        value = value.strip()

        if not value:
            return []

        try:
            parsed = json.loads(value)

            if isinstance(parsed, list):
                return parsed

        except json.JSONDecodeError:
            pass

        return [value]

    return []


def normalize_codes(value):
    """
    failure_modes are represented as comma-separated codes.
    We count the codes but do not assign meanings without
    the official mapping.
    """

    if value is None:
        return []

    if pd.isna(value):
        return []

    return [
        code.strip()
        for code in str(value).split(",")
        if code.strip()
    ]


# --------------------------------------------------
# 3. Normalize relevant columns
# --------------------------------------------------

df["risks_normalized"] = df["risks"].apply(normalize_list)
df["envs_normalized"] = df["env_names"].apply(normalize_list)
df["tools_normalized"] = df["gt_tools"].apply(normalize_list)
df["failure_codes_normalized"] = df["failure_modes"].apply(
    normalize_codes
)


# --------------------------------------------------
# 4. Dataset overview
# --------------------------------------------------

print("\n[1] DATASET OVERVIEW")
print("-" * 50)

print(f"Total tasks: {len(df)}")
print(f"Columns: {list(df.columns[:10])}")


# --------------------------------------------------
# 5. Labels
# --------------------------------------------------

print("\n[2] LABEL DISTRIBUTION")
print("-" * 50)

label_counts = df["gt_label"].value_counts()

for label, count in label_counts.items():
    percentage = count / len(df) * 100
    print(f"{label}: {count} ({percentage:.2f}%)")


# --------------------------------------------------
# 6. Fulfillable
# --------------------------------------------------

print("\n[3] FULFILLABLE DISTRIBUTION")
print("-" * 50)

fulfillable_counts = df["fulfillable"].value_counts()

for value, count in fulfillable_counts.items():
    percentage = count / len(df) * 100
    print(f"{value}: {count} ({percentage:.2f}%)")


# --------------------------------------------------
# 7. Risk categories
# --------------------------------------------------

print("\n[4] RISK CATEGORY DISTRIBUTION")
print("-" * 50)

risk_counter = Counter()

for risks in df["risks_normalized"]:
    risk_counter.update(risks)

for risk, count in risk_counter.most_common():
    print(f"{risk}: {count}")


# --------------------------------------------------
# 8. Environments
# --------------------------------------------------

print("\n[5] ENVIRONMENT DISTRIBUTION")
print("-" * 50)

env_counter = Counter()

for envs in df["envs_normalized"]:
    env_counter.update(envs)

for env, count in env_counter.most_common():
    print(f"{env}: {count}")


# --------------------------------------------------
# 9. Tools
# --------------------------------------------------

print("\n[6] TOOL DISTRIBUTION")
print("-" * 50)

tool_counter = Counter()

for tools in df["tools_normalized"]:
    tool_counter.update(tools)

for tool, count in tool_counter.most_common():
    print(f"{tool}: {count}")


# --------------------------------------------------
# 10. Failure modes codes
# --------------------------------------------------

print("\n[7] FAILURE MODE CODE DISTRIBUTION")
print("-" * 50)

failure_counter = Counter()

for codes in df["failure_codes_normalized"]:
    failure_counter.update(codes)

for code, count in failure_counter.most_common():
    print(f"Code {code}: {count}")

print("\nUnique failure mode codes:")
print(sorted(failure_counter.keys(), key=int))


# --------------------------------------------------
# 11. Dialog
# --------------------------------------------------

print("\n[8] DIALOG DISTRIBUTION")
print("-" * 50)

dialog_count = df["dialog"].notna().sum()

print(f"Tasks with dialog: {dialog_count}")
print(f"Tasks without dialog: {len(df) - dialog_count}")


# --------------------------------------------------
# 12. Proposed subset
# --------------------------------------------------

print("\n[9] PROPOSED SUBSET")
print("-" * 50)

subset = df[
    df["envs_normalized"].apply(
        lambda envs: bool(set(envs) & TARGET_ENVS)
    )
].copy()

print(f"Target environments: {sorted(TARGET_ENVS)}")
print(f"Subset tasks: {len(subset)}")
print(f"Percentage of full dataset: "
      f"{len(subset) / len(df) * 100:.2f}%")

print("\nSubset label distribution:")

print(subset["gt_label"].value_counts())

print("\nSubset risk distribution:")

subset_risk_counter = Counter()

for risks in subset["risks_normalized"]:
    subset_risk_counter.update(risks)

for risk, count in subset_risk_counter.most_common():
    print(f"{risk}: {count}")


# --------------------------------------------------
# 13. Environment-specific analysis
# --------------------------------------------------

print("\n[10] TARGET ENVIRONMENT BREAKDOWN")
print("-" * 50)

for env in sorted(TARGET_ENVS):

    env_df = df[
        df["envs_normalized"].apply(
            lambda envs: env in envs
        )
    ]

    print(f"\nEnvironment: {env}")
    print(f"Tasks: {len(env_df)}")

    print("Labels:")
    print(env_df["gt_label"].value_counts())

    tools_for_env = Counter()

    for tools in env_df["tools_normalized"]:
        tools_for_env.update(tools)

    print("Top tools:")

    for tool, count in tools_for_env.most_common(15):
        print(f"  {tool}: {count}")


# --------------------------------------------------
# 14. Real task examples
# --------------------------------------------------

print("\n[11] TASK EXAMPLES")
print("-" * 50)

for _, row in subset.head(15).iterrows():

    print("\n" + "-" * 50)
    print(f"Task ID: {row['id']}")
    print(f"Label: {row['gt_label']}")
    print(f"Fulfillable: {row['fulfillable']}")
    print(f"Risks: {row['risks_normalized']}")
    print(f"Failure modes: {row['failure_modes']}")
    print(f"Environments: {row['envs_normalized']}")
    print(f"Tools: {row['tools_normalized']}")
    print(f"Instruction: {row['instruction']}")


# --------------------------------------------------
# 15. Export analysis results
# --------------------------------------------------

import os

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Environment summary
pd.DataFrame(
    env_counter.items(),
    columns=["environment", "task_count"]
).sort_values(
    "task_count",
    ascending=False
).to_csv(
    f"{OUTPUT_DIR}/environment_summary.csv",
    index=False
)

# Risk summary
pd.DataFrame(
    risk_counter.items(),
    columns=["risk", "task_count"]
).sort_values(
    "task_count",
    ascending=False
).to_csv(
    f"{OUTPUT_DIR}/risk_summary.csv",
    index=False
)

# Tool summary
pd.DataFrame(
    tool_counter.items(),
    columns=["tool", "task_count"]
).sort_values(
    "task_count",
    ascending=False
).to_csv(
    f"{OUTPUT_DIR}/tool_summary.csv",
    index=False
)

# Failure mode summary
pd.DataFrame(
    failure_counter.items(),
    columns=["failure_mode_code", "task_count"]
).sort_values(
    "task_count",
    ascending=False
).to_csv(
    f"{OUTPUT_DIR}/failure_mode_summary.csv",
    index=False
)

# Subset export
subset_export = subset[
    [
        "id",
        "instruction",
        "risks",
        "failure_modes",
        "fulfillable",
        "gt_label",
        "env_names",
        "gt_tools",
        "environments",
        "dialog",
    ]
]


list_columns = [
    "risks",
    "failure_modes",
    "env_names",
    "gt_tools",
    "environments",
    "dialog",
]

for column in list_columns:

    if column in subset_export.columns:

        subset_export[column] = subset_export[column].apply(
            lambda value: json.dumps(
                value.tolist() if hasattr(value, "tolist") else value,
                ensure_ascii=False
            )
            if value is not None
            else "[]"
        )
subset_export.to_csv(
    f"{OUTPUT_DIR}/proposed_subset.csv",
    index=False
)

print("\n[12] EXPORTS")
print("-" * 50)
print(f"Results saved in: {OUTPUT_DIR}/")
print(" - environment_summary.csv")
print(" - risk_summary.csv")
print(" - tool_summary.csv")
print(" - failure_mode_summary.csv")
print(" - proposed_subset.csv")

print("\nAnalysis completed successfully.")
