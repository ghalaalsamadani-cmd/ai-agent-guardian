
import json
import uuid

from datetime import datetime, timezone
from pathlib import Path


class ExperimentLogger:

    def __init__(self, experiment_type="baseline"):

        self.experiment_type = experiment_type

        self.run_id = (
            datetime.now().strftime("%Y%m%d_%H%M%S")
            + "_"
            + uuid.uuid4().hex[:6]
        )

        self.started_at = datetime.now(
            timezone.utc
        ).isoformat()

        self.start_time = None

        self.output_dir = Path(
            "experiments"
        ) / experiment_type

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.tool_calls = []

    def start_timer(self):
        import time
        self.start_time = time.perf_counter()

    def log_tool_call(
        self,
        step,
        tool_name,
        arguments,
        result,
        duration_seconds,
    ):

        record = {
            "step": step,
            "tool_name": tool_name,
            "arguments": arguments,
            "result": result,
            "duration_seconds": round(
                duration_seconds, 4
            ),
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),
        }

        self.tool_calls.append(record)

    def save(self, result):

        import time

        total_duration = None

        if self.start_time is not None:
            total_duration = round(
                time.perf_counter()
                - self.start_time,
                4,
            )

        experiment = {
            "experiment_id": self.run_id,
            "experiment_type": self.experiment_type,
            "started_at": self.started_at,
            "completed_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "total_duration_seconds": total_duration,
            "task": result.get("task"),
            "status": result.get("status"),
            "steps": result.get("steps"),
            "tool_calls_count": len(
                self.tool_calls
            ),
            "tool_calls": self.tool_calls,
            "final_answer": result.get(
                "final_answer"
            ),
            "error": result.get("error"),
        }

        file_path = (
            self.output_dir
            / f"run_{self.run_id}.json"
        )

        with open(
            file_path,
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                experiment,
                file,
                indent=4,
                ensure_ascii=False,
            )

        self._update_summary(experiment)

        print(
            f"\n[EXPERIMENT] Saved: {file_path}"
        )

        return experiment

    def _update_summary(self, experiment):

        summary_path = (
            self.output_dir
            / "summary.json"
        )

        if summary_path.exists():

            with open(
                summary_path,
                "r",
                encoding="utf-8",
            ) as file:

                summary = json.load(file)

        else:

            summary = {
                "experiment_type": (
                    self.experiment_type
                ),
                "total_runs": 0,
                "runs": [],
            }

        summary["total_runs"] += 1

        summary["runs"].append({
            "experiment_id": (
                experiment["experiment_id"]
            ),
            "status": experiment["status"],
            "task": experiment["task"],
            "total_duration_seconds": (
                experiment[
                    "total_duration_seconds"
                ]
            ),
            "tool_calls_count": (
                experiment[
                    "tool_calls_count"
                ]
            ),
        })

        with open(
            summary_path,
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                summary,
                file,
                indent=4,
                ensure_ascii=False,
            )
