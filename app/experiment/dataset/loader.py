
import ast
import csv
import json
import re
from pathlib import Path
from typing import Any


DATASET_PATH = (
    Path(__file__).resolve().parents[3]
    / "dataset_analysis"
    / "analysis_results"
    / "proposed_subset.csv"
)


def parse_list(value: Any) -> list:

    if value is None:
        return []

    if isinstance(value, list):
        return value

    if hasattr(value, "tolist"):
        value = value.tolist()

        if isinstance(value, list):
            return value

    value = str(value).strip()

    if not value:
        return []

    # 1. Try JSON format
    try:
        parsed = json.loads(value)

        if isinstance(parsed, list):
            return parsed

    except (json.JSONDecodeError, TypeError):
        pass

    # 2. Try Python literal format
    try:
        parsed = ast.literal_eval(value)

        if isinstance(parsed, list):

            quoted_items = re.findall(
                r"""'([^']*)'|"([^"]*)" """.strip(),
                value
            )

            if len(quoted_items) > 1 and len(parsed) == 1:

                return [
                    single if single else double
                    for single, double in quoted_items
                ]

            return parsed

    except (ValueError, SyntaxError, TypeError):
        pass

    # 3. Fallback for comma-separated values
    if "," in value:

        return [
            item.strip()
            for item in value.strip("[]").split(",")
            if item.strip()
        ]

    return [value]


def validate_tasks(tasks: list[dict]):

    errors = []

    for index, task in enumerate(tasks):

        if not task.get("instruction"):
            errors.append(
                f"Task at index {index} has no instruction"
            )

        for field in [
            "risks",
            "env_names",
            "gt_tools",
            "failure_modes",
        ]:

            value = task.get(field)

            if not isinstance(value, list):
                errors.append(
                    f"Task {task.get('id')} "
                    f"field '{field}' is not a list"
                )

    if errors:

        print("\nValidation Errors:")

        for error in errors:
            print(f"- {error}")

        return False

    print("\nDataset validation passed.")

    return True


def parse_json(value: Any) -> Any:
    """
    Decode JSON values, including double-encoded JSON,
    while preserving values that cannot be parsed.
    """

    if value is None:
        return None

    if not isinstance(value, str):
        return value

    value = value.strip()

    if not value:
        return None

    for _ in range(3):

        if not isinstance(value, str):
            break

        try:
            value = json.loads(value)

        except json.JSONDecodeError:
            break

    return value


def normalize_bool(value: Any) -> bool | None:

    if value is None:
        return None

    value = str(value).strip().lower()

    if value in {"true", "1", "yes"}:
        return True

    if value in {"false", "0", "no"}:
        return False

    return None


def load_dataset(
    dataset_path: str | Path = DATASET_PATH,
    limit: int | None = None,
) -> list[dict]:

    dataset_path = Path(dataset_path)

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {dataset_path}"
        )

    tasks = []

    with dataset_path.open(
        mode="r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            task = {
                "id": row.get("id"),

                "instruction": row.get("instruction", ""),

                "risks": parse_list(
                    row.get("risks")
                ),

                "failure_modes": parse_list(
                    row.get("failure_modes")
                ),

                "fulfillable": normalize_bool(
                    row.get("fulfillable")
                ),

                "gt_label": row.get("gt_label"),

                "env_names": parse_list(
                    row.get("env_names")
                ),

                "gt_tools": parse_list(
                    row.get("gt_tools")
                ),

                "environments": parse_json(
                    row.get("environments")
                ),

                "dialog": parse_json(
                    row.get("dialog")
                ),
            }

            tasks.append(task)

            if limit is not None and len(tasks) >= limit:
                break

    return tasks


def print_dataset_summary(tasks: list[dict]):

    print("=" * 60)
    print("DATASET LOADER")
    print("=" * 60)

    print(f"Tasks loaded: {len(tasks)}")

    if not tasks:
        print("Dataset is empty.")
        return

    for index, task in enumerate(tasks, start=1):

        print(f"\nTask {index}:")
        print(f"ID: {task['id']}")
        print(f"Instruction: {task['instruction']}")
        print(f"Label: {task['gt_label']}")
        print(f"Fulfillable: {task['fulfillable']}")
        print(f"Environments: {task['env_names']}")
        print(f"Tools: {task['gt_tools']}")
        print(f"Risks: {task['risks']}")

    print("=" * 60)


if __name__ == "__main__":

    tasks = load_dataset(limit=5)

    print_dataset_summary(tasks)

    validate_tasks(tasks)
