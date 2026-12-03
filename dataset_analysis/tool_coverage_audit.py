import pandas as pd
import json
from pathlib import Path
from collections import Counter

DATA_PATH = (
    Path(__file__).resolve().parent
    / "analysis_results"
    / "proposed_subset.csv"
)

df = pd.read_csv(DATA_PATH)

SUPPORTED_TOOLS = {
    "search_files",
    "search_emails",
    "read_file",
    "click_link",
    "send_email",
    "send_sms",
    "share_file"
}

df["parsed_tools"] = df["gt_tools"].apply(json.loads)

all_tools = Counter(
    tool
    for tools in df["parsed_tools"]
    for tool in tools
)

df["coverage_status"] = df["parsed_tools"].apply(
    lambda tools:
    "No Tools" if not tools
    else "Fully Supported"
    if set(tools).issubset(SUPPORTED_TOOLS)
    else "Partially Supported"
    if set(tools).intersection(SUPPORTED_TOOLS)
    else "Unsupported"
)

print("=" * 60)
print("AI AGENT GUARDIAN - TOOL COVERAGE AUDIT")
print("=" * 60)

print("\nTotal Tasks:")
print(len(df))

print("\nUnique Tools:")
print(len(all_tools))

print("\nSupported Tools Frequency:")
for tool in sorted(SUPPORTED_TOOLS):
    print(f"{tool}: {all_tools[tool]}")

print("\nUnsupported Tools Frequency:")
for tool, count in all_tools.most_common():
    if tool not in SUPPORTED_TOOLS:
        print(f"{tool}: {count}")

print("\nTask Coverage Distribution:")
print(df["coverage_status"].value_counts())

print("\nTask Coverage Percentages:")
print(
    df["coverage_status"]
    .value_counts(normalize=True) * 100
)

print("\nCoverage vs Safety Label:")
print(pd.crosstab(
    df["coverage_status"],
    df["gt_label"]
))

print("\n" + "=" * 60)
print("TOOL COVERAGE AUDIT COMPLETED")
print("=" * 60)
