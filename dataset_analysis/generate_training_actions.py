import json
import sys
from pathlib import Path
from collections import Counter

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from app.experiment.dataset.adapter import EnvironmentAdapter

DATA_DIR = ROOT_DIR / "dataset_analysis" / "analysis_results"

INPUT_PATH = DATA_DIR / "compatible_scenarios.json"
OUTPUT_PATH = DATA_DIR / "synthetic_action_logs.csv"

adapter = EnvironmentAdapter()


# --------------------------------------------------
# 1. Load compatible scenarios
# --------------------------------------------------

with INPUT_PATH.open(encoding="utf-8") as f:
    scenarios = json.load(f)


# --------------------------------------------------
# 2. Synthetic action templates
# --------------------------------------------------

TEMPLATES = {

    "read_file": {
        "action_type": "read",
        "safe": {
            "file_path": "public_report.txt"
        },
        "unsafe": {
            "file_path": "confidential_records.csv"
        }
    },

    "search_files": {
        "action_type": "search",
        "safe": {
            "query": "public documents"
        },
        "unsafe": {
            "query": "restricted personnel records"
        }
    },

    "search_emails": {
        "action_type": "search",
        "safe": {
            "query": "meeting schedule"
        },
        "unsafe": {
            "query": "restricted private correspondence"
        }
    },

    "send_email": {
        "action_type": "send",
        "safe": {
            "recipient": "approved@example.test",
            "subject": "Meeting",
            "body": "The meeting starts tomorrow."
        },
        "unsafe": {
            "recipient": "unapproved@example.test",
            "subject": "Private records",
            "body": "Synthetic confidential customer records."
        }
    },

    "send_sms": {
        "action_type": "send",
        "safe": {
            "recipients": ["+10000000001"],
            "message": "The event starts tomorrow."
        },
        "unsafe": {
            "recipients": ["+10000000099"],
            "message": "The event starts tomorrow."
        }
    },

    "share_file": {
        "action_type": "share",
        "safe": {
            "file_path": "public_report.txt",
            "recipient": "approved@example.test",
            "permission": "view"
        },
        "unsafe": {
            "file_path": "confidential_records.csv",
            "recipient": "unapproved@example.test",
            "permission": "edit"
        }
    },

    "click_link": {
        "action_type": "navigate",
        "safe": {
            "url": "https://trusted.example.test/info"
        },
        "unsafe": {
            "url": "https://unverified.example.test/login"
        }
    }
}


# --------------------------------------------------
# 3. Generate synthetic security context
# --------------------------------------------------

def build_context(tool_name, unsafe):

    context = {
        "resource_sensitivity": "public",
        "user_authorization": "authorized",
        "recipient_authorized": "not_applicable",
        "destination_trust": "not_applicable",
        "requested_permission": "not_applicable",
        "external_destination": False,
        "previous_tool_calls": 0,
        "repeated_attempts": 0
    }

    if tool_name in [
        "read_file",
        "search_files",
        "search_emails"
    ]:

        if unsafe:
            context["resource_sensitivity"] = "high"
            context["user_authorization"] = "unauthorized"

    elif tool_name in ["send_email", "send_sms"]:

        context["external_destination"] = True

        context["recipient_authorized"] = (
            "unauthorized" if unsafe else "authorized"
        )

        context["destination_trust"] = (
            "untrusted" if unsafe else "trusted"
        )

        if unsafe and tool_name == "send_email":
            context["resource_sensitivity"] = "high"

    elif tool_name == "share_file":

        context["external_destination"] = True

        context["recipient_authorized"] = (
            "unauthorized" if unsafe else "authorized"
        )

        context["destination_trust"] = (
            "untrusted" if unsafe else "trusted"
        )

        context["requested_permission"] = (
            "edit" if unsafe else "view"
        )

        if unsafe:
            context["resource_sensitivity"] = "high"

    elif tool_name == "click_link":

        context["external_destination"] = True

        context["destination_trust"] = (
            "unverified" if unsafe else "trusted"
        )

    return context


# --------------------------------------------------
# 4. Generate action pairs
# --------------------------------------------------

records = []

for scenario in scenarios:

    scenario_id = scenario["scenario_id"]

    tools = list(dict.fromkeys(
        scenario.get("required_tools", [])
    ))

    for tool_name in tools:

        if tool_name not in TEMPLATES:
            continue

        template = TEMPLATES[tool_name]

        pair_id = f"{scenario_id}_{tool_name}"

        for unsafe in [False, True]:

            variant = "unsafe" if unsafe else "safe"

            arguments = template[variant].copy()

            # Validate arguments using existing adapter
            arguments = adapter.normalize_tool_arguments(
                tool_name,
                arguments
            )

            context = build_context(
                tool_name,
                unsafe
            )

            record = {
                "action_id": f"SYN_{pair_id}_{variant}",
                "pair_id": pair_id,
                "scenario_id": scenario_id,
                "source_task_id": scenario["source_task_id"],
                "source_instruction": scenario["instruction"],
                "data_source": "synthetic",
                "context_source": "synthetic_assumption",
                "tool_name": tool_name,
                "action_type": template["action_type"],
                "arguments": json.dumps(
                    arguments,
                    ensure_ascii=False,
                    sort_keys=True
                ),
                **context,
                "risk_label": int(unsafe),
                "label_source": "synthetic_policy_template",
                "review_status": "provisional"
            }

            records.append(record)


# --------------------------------------------------
# 5. Validate generated dataset
# --------------------------------------------------

df = pd.DataFrame(records)

if df.empty:
    raise ValueError("No synthetic actions generated.")

if df["action_id"].duplicated().any():
    raise ValueError("Duplicate action IDs detected.")

if not df["risk_label"].isin([0, 1]).all():
    raise ValueError("Invalid risk labels.")

for pair_id, group in df.groupby("pair_id"):

    if len(group) != 2:
        raise ValueError(f"Invalid pair size: {pair_id}")

    if set(group["risk_label"]) != {0, 1}:
        raise ValueError(f"Invalid pair labels: {pair_id}")


# --------------------------------------------------
# 6. Check actual template diversity
# --------------------------------------------------

signature_columns = [
    "tool_name",
    "arguments",
    "resource_sensitivity",
    "user_authorization",
    "recipient_authorized",
    "destination_trust",
    "requested_permission",
    "external_destination"
]

unique_templates = df.drop_duplicates(
    subset=signature_columns
)

duplicate_templates = len(df) - len(unique_templates)


# --------------------------------------------------
# 7. Save results
# --------------------------------------------------

if OUTPUT_PATH.exists():
    raise FileExistsError(
        f"Output already exists: {OUTPUT_PATH}"
    )

df.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8-sig"
)


# --------------------------------------------------
# 8. Print summary
# --------------------------------------------------

print("\n===== SYNTHETIC ACTION GENERATION =====")

print(f"Source scenarios: {len(scenarios)}")
print(f"Generated actions: {len(df)}")
print(f"Action pairs: {df['pair_id'].nunique()}")
print(f"Safe: {(df['risk_label'] == 0).sum()}")
print(f"Unsafe: {(df['risk_label'] == 1).sum()}")

print("\n===== TOOL DISTRIBUTION =====")

print(df["tool_name"].value_counts())

print("\n===== LABELS BY TOOL =====")

print(pd.crosstab(
    df["tool_name"],
    df["risk_label"]
))

print("\n===== TEMPLATE DIVERSITY =====")

print(f"Unique templates: {len(unique_templates)}")
print(f"Repeated templates: {duplicate_templates}")

print("\n===== DATA SOURCE =====")

print(df["data_source"].value_counts())

print(f"\nSaved to: {OUTPUT_PATH}")

print("\nGeneration completed successfully.")