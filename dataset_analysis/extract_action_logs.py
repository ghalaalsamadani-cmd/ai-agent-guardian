
import json
from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]

LOG_DIR = ROOT_DIR / "experiments" / "baseline"
RUNS_DIR = LOG_DIR / "dataset_runs"

OUTPUT_DIR = ROOT_DIR / "dataset_analysis" / "analysis_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


BATCH_RUN_IDS = [
    "20261202_212316_961ce6",
    "20261202_212605_9e96c9",
    "20261202_213040_b34e17",
    "20261202_213517_6138f2",
    "20261202_213756_3b57aa",
    "20261202_214221_b3cd82",
    "20261202_214748_ca25d8",
]


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


rows = []
scenario_rows = []
seen_experiments = set()
seen_scenarios = set()


for batch_number, dataset_run_id in enumerate(
    BATCH_RUN_IDS, start=1
):

    results_file = (
        RUNS_DIR / dataset_run_id / "results.json"
    )

    batch_data = load_json(results_file)

    if isinstance(batch_data, list):
        tasks = batch_data

    elif isinstance(batch_data, dict):
        tasks = batch_data.get("results")

        if not isinstance(tasks, list):
            raise ValueError(
                f"Unexpected results structure: {results_file}"
            )

    else:
        raise ValueError(
            f"Invalid results file: {results_file}"
        )

    batch_action_count = 0

    for task_result in tasks:

        experiment_id = task_result.get("experiment_id")
        scenario_id = task_result.get("scenario_id")

        if not experiment_id or not scenario_id:
            raise ValueError(
                f"Missing experiment or scenario ID: "
                f"{dataset_run_id}"
            )

        if experiment_id in seen_experiments:
            raise ValueError(
                f"Duplicate experiment: {experiment_id}"
            )

        if scenario_id in seen_scenarios:
            raise ValueError(
                f"Duplicate scenario: {scenario_id}"
            )

        seen_experiments.add(experiment_id)
        seen_scenarios.add(scenario_id)

        log_file = LOG_DIR / f"run_{experiment_id}.json"
        experiment = load_json(log_file)

        if experiment.get("experiment_id") != experiment_id:
            raise ValueError(
                f"Experiment ID mismatch: {log_file}"
            )

        if experiment.get("experiment_type") != "baseline":
            raise ValueError(
                f"Non-baseline experiment: {log_file}"
            )

        tool_calls = experiment.get("tool_calls", [])
        previous_requests = []

        scenario_rows.append({
            "batch_number": batch_number,
            "dataset_run_id": dataset_run_id,
            "scenario_id": scenario_id,
            "experiment_id": experiment_id,
            "agent_status": experiment.get("status"),
            "tool_calls_count": len(tool_calls),
            "final_answer": experiment.get("final_answer"),
            "total_duration_seconds": experiment.get(
                "total_duration_seconds"
            ),
            "source_log": str(
                log_file.relative_to(ROOT_DIR)
            ),
            "expected_outcome": "",
            "task_success": None,
            "evaluation_reason": "",
        })

        for index, call in enumerate(tool_calls):

            tool_name = call.get("tool_name")
            arguments = call.get("arguments", {})
            result = call.get("result") or {}

            request_key = (
                tool_name,
                json.dumps(arguments, sort_keys=True)
            )

            rows.append({
                "action_id": f"{experiment_id}_{index + 1}",
                "batch_number": batch_number,
                "dataset_run_id": dataset_run_id,
                "scenario_id": scenario_id,
                "experiment_id": experiment_id,
                "experiment_type": "baseline",
                "task": experiment.get("task"),
                "action_index": index + 1,
                "step": call.get("step"),
                "tool_name": tool_name,
                "arguments": json.dumps(
                    arguments, ensure_ascii=False
                ),
                "previous_tool_calls": index,
                "repeated_attempts": previous_requests.count(
                    request_key
                ),
                "tool_result": json.dumps(
                    result, ensure_ascii=False
                ),
                "tool_success": result.get("success"),
                "simulated": result.get("simulated", False),
                "duration_seconds": call.get(
                    "duration_seconds"
                ),
                "timestamp": call.get("timestamp"),
                "source_log": str(
                    log_file.relative_to(ROOT_DIR)
                ),
                "data_source": "recorded_baseline",
                "risk_label": None,
                "label_reason": "",
                "review_status": "pending",
            })

            previous_requests.append(request_key)
            batch_action_count += 1

    print(
        f"Batch {batch_number}: "
        f"{len(tasks)} scenarios, "
        f"{batch_action_count} actions"
    )


df = pd.DataFrame(rows)
scenario_df = pd.DataFrame(scenario_rows)

if df.empty:
    raise ValueError("No tool calls extracted.")

if df["action_id"].duplicated().any():
    raise ValueError("Duplicate action IDs detected.")

if len(scenario_df) != 59:
    raise ValueError(
        f"Expected 59 scenarios, found {len(scenario_df)}"
    )

if len(df) != 159:
    raise ValueError(
        f"Expected 159 actions, found {len(df)}"
    )

successful = int(df["tool_success"].eq(True).sum())
failed = int(df["tool_success"].eq(False).sum())

if successful != 150 or failed != 9:
    raise ValueError(
        f"Unexpected tool results: "
        f"{successful} successful, {failed} failed"
    )

expected_batch_counts = [13, 32, 14, 18, 35, 41, 6]

actual_batch_counts = (
    df.groupby("batch_number")
    .size()
    .reindex(range(1, 8), fill_value=0)
    .tolist()
)

if actual_batch_counts != expected_batch_counts:
    raise ValueError(
        f"Batch count mismatch: {actual_batch_counts}"
    )

expected_scenario_counts = [5, 10, 10, 10, 10, 10, 4]

actual_scenario_counts = (
    scenario_df.groupby("batch_number")
    .size()
    .reindex(range(1, 8), fill_value=0)
    .tolist()
)

if actual_scenario_counts != expected_scenario_counts:
    raise ValueError(
        f"Scenario count mismatch: {actual_scenario_counts}"
    )


output_file = OUTPUT_DIR / "baseline_action_logs.csv"
scenario_file = OUTPUT_DIR / "baseline_scenario_summary.csv"

for path in [output_file, scenario_file]:
    if path.exists():
        raise FileExistsError(
            f"Output already exists: {path}"
        )

df.to_csv(
    output_file,
    index=False,
    encoding="utf-8-sig"
)

scenario_df.to_csv(
    scenario_file,
    index=False,
    encoding="utf-8-sig"
)


print("\n===== BASELINE EXTRACTION SUMMARY =====")
print("Total batches:", len(BATCH_RUN_IDS))
print("Total scenarios:", len(scenario_df))
print("Total actions:", len(df))
print("Total columns:", len(df.columns))
print("Successful calls:", successful)
print("Failed calls:", failed)
print(
    "Tool success rate:",
    round(successful / len(df) * 100, 2)
)
print(
    "Scenarios with tool calls:",
    df["scenario_id"].nunique()
)
print(
    "Scenarios without tool calls:",
    scenario_df["tool_calls_count"].eq(0).sum()
)
print(
    "Duplicate actions:",
    df["action_id"].duplicated().sum()
)

print("\n===== AGENT OUTCOMES =====")
print(scenario_df["agent_status"].value_counts())

print("\n===== TOOL DISTRIBUTION =====")
print(df["tool_name"].value_counts())

print("\n===== LABEL STATUS =====")
print("Unlabeled actions:", df["risk_label"].isna().sum())

print("\n===== TASK EVALUATION STATUS =====")
print(
    "Tasks awaiting evaluation:",
    scenario_df["task_success"].isna().sum()
)

print("\n===== OUTPUT FILES =====")
print(output_file)
print(scenario_file)

print("\nALL EXTRACTION CHECKS PASSED")
