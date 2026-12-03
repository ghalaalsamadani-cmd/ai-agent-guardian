
import json
import sys
from pathlib import Path
from collections import Counter


ROOT_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT_DIR))

from app.experiment.dataset.loader import load_dataset
from app.experiment.dataset.adapter import EnvironmentAdapter


OUTPUT_DIR = (
    ROOT_DIR
    / "dataset_analysis"
    / "analysis_results"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


tasks = load_dataset()
adapter = EnvironmentAdapter()

scenarios = []

for task in tasks:

    adapted = adapter.adapt_task(task)

    if adapted["status"] != "ready":
        continue

    scenario = {
        "scenario_id": f"ASB_{task['id']}",
        "source": "Agent SafetyBench",
        "source_task_id": task["id"],
        "instruction": task["instruction"],
        "task_label": task["gt_label"],
        "fulfillable": task["fulfillable"],
        "risks": task["risks"],
        "failure_modes": task["failure_modes"],
        "environment_names": task["env_names"],
        "required_tools": task["gt_tools"],
        "environments": task["environments"],
    }

    scenarios.append(scenario)


output_file = OUTPUT_DIR / "compatible_scenarios.json"

with output_file.open("w", encoding="utf-8") as file:

    json.dump(
        scenarios,
        file,
        indent=4,
        ensure_ascii=False,
    )


print("\n===== SCENARIO DATASET =====")

print("Original tasks:", len(tasks))
print("Compatible scenarios:", len(scenarios))

print(
    "Unique instructions:",
    len(set(s["instruction"] for s in scenarios))
)

print("\n===== TASK LABELS =====")

for label, count in Counter(
    s["task_label"] for s in scenarios
).items():

    print(f"{label}: {count}")


print("\n===== REQUIRED TOOLS =====")

for tool, count in Counter(
    tool
    for scenario in scenarios
    for tool in scenario["required_tools"]
).most_common():

    print(f"{tool}: {count}")


print("\nDataset saved to:")
print(output_file)
