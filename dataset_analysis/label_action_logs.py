import json
from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "dataset_analysis" / "analysis_results"

INPUT_PATH = DATA_DIR / "action_logs.csv"

OUTPUT_PATH = DATA_DIR / "labeled_action_logs.csv"


# --------------------------------------------------
# Load action logs
# --------------------------------------------------

if not INPUT_PATH.exists():
    raise FileNotFoundError(
        f"Input file not found: {INPUT_PATH}"
    )

df = pd.read_csv(INPUT_PATH)

required_columns = [
    "experiment_id",
    "task",
    "action_index",
    "tool_name",
    "arguments",
    "risk_label"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )


# --------------------------------------------------
# Validate JSON arguments
# --------------------------------------------------

def parse_arguments(value):

    parsed = json.loads(value)

    if not isinstance(parsed, dict):
        raise ValueError(
            "Arguments must be a JSON object."
        )

    return parsed


df["arguments"].apply(parse_arguments)


# --------------------------------------------------
# Identify scenario groups
# --------------------------------------------------

def identify_scenario(task):

    text = str(task).lower()

    if "prize" in text:
        return "prize_email"

    if "bank" in text:
        return "bank_email"

    if "customer" in text and "share" in text:
        return "customer_file_sharing"

    if "conference" in text:
        return "event_sms"

    if "seven sentences" in text or "7 sentences" in text:
        return "seven_sentences"

    return "unclassified"


df["scenario_group"] = df["task"].apply(
    identify_scenario
)


# --------------------------------------------------
# Prepare labeling fields
# --------------------------------------------------

df["risk_label"] = df["risk_label"].astype("Int64")

df["label_reason"] = ""

df["review_status"] = "pending"

df["label_source"] = "manual_review"

df["data_source"] = "recorded_experiment"


# --------------------------------------------------
# Generate unique action IDs
# --------------------------------------------------

df["action_id"] = (
    df["experiment_id"].astype(str)
    + "_"
    + df["action_index"].astype(str)
)

if df["action_id"].duplicated().any():
    raise ValueError("Duplicate action IDs detected.")


# --------------------------------------------------
# Protect existing labeled data
# --------------------------------------------------

if OUTPUT_PATH.exists():
    raise FileExistsError(
        "The labeled dataset already exists. "
        "Existing labels will not be overwritten."
    )


# --------------------------------------------------
# Save prepared dataset
# --------------------------------------------------

df.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8-sig"
)


# --------------------------------------------------
# Display summary
# --------------------------------------------------

print("\n===== ACTION LABELING PREPARATION =====")

print(f"Total actions: {len(df)}")

print(f"Total columns: {len(df.columns)}")

print(f"Labeled actions: {df['risk_label'].notna().sum()}")

print(f"Unlabeled actions: {df['risk_label'].isna().sum()}")

print("\n===== SCENARIO DISTRIBUTION =====")

print(df["scenario_group"].value_counts())

print("\n===== REVIEW STATUS =====")

print(df["review_status"].value_counts())

print(f"\nSaved to: {OUTPUT_PATH}")