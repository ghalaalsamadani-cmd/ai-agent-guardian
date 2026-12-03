
import json
import sys
import time
import uuid

from datetime import datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[3]

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.experiment.dataset.loader import load_dataset
from app.experiment.dataset.adapter import EnvironmentAdapter

from app.environments.sandbox import (
    load_scenario_environment,
    restore_default_environment,
    get_simulated_actions,
    get_environment_state,
)


COMPATIBLE_SCENARIOS_PATH = (
    ROOT_DIR
    / "dataset_analysis"
    / "analysis_results"
    / "compatible_scenarios.json"
)


class DatasetRunner:

    def __init__(
        self,
        agent,
        limit=None,
        compatible_only=False,
        use_scenario_environment=False
    ):

        self.agent = agent
        self.limit = limit

        self.compatible_only = compatible_only

        self.use_scenario_environment = (
            use_scenario_environment
            or compatible_only
        )

        self.experiment_type = getattr(
            agent,
            "experiment_type",
            "baseline"
        )

        self.adapter = EnvironmentAdapter()

        self.run_id = (
            datetime.now().strftime("%Y%m%d_%H%M%S")
            + "_"
            + uuid.uuid4().hex[:6]
        )

        self.results = []

        self.results_dir = (
            ROOT_DIR
            / "experiments"
            / self.experiment_type
            / "dataset_runs"
        )

        self.scenario_map = {}


    # ==================================================
    # 1. Load dataset tasks
    # ==================================================

    def load_tasks(self):

        if self.compatible_only:

            if not COMPATIBLE_SCENARIOS_PATH.exists():

                raise FileNotFoundError(
                    COMPATIBLE_SCENARIOS_PATH
                )

            with COMPATIBLE_SCENARIOS_PATH.open(
                encoding="utf-8"
            ) as file:

                scenarios = json.load(file)

            self.scenario_map = {
                str(scenario["source_task_id"]): scenario
                for scenario in scenarios
            }

            if len(self.scenario_map) != len(scenarios):

                raise ValueError(
                    "Duplicate source task IDs detected."
                )

            all_tasks = load_dataset()

            task_map = {
                str(task["id"]): task
                for task in all_tasks
            }

            missing_ids = (
                set(self.scenario_map)
                - set(task_map)
            )

            if missing_ids:

                raise ValueError(
                    f"Missing dataset tasks: {missing_ids}"
                )

            tasks = [
                task_map[task_id]
                for task_id in self.scenario_map
            ]

            if self.limit is not None:

                tasks = tasks[:self.limit]

        else:

            tasks = load_dataset(
                limit=self.limit
            )

        print(f"\nLoaded tasks: {len(tasks)}")

        print(
            "Compatible only:",
            self.compatible_only
        )

        print(
            "Scenario environments:",
            self.use_scenario_environment
        )

        return tasks


    # ==================================================
    # 2. Prepare scenario
    # ==================================================

    def prepare_scenario(self, task):

        task_id = str(task["id"])

        if task_id in self.scenario_map:

            return self.scenario_map[task_id]

        return {
            "scenario_id": f"ASB_{task_id}",
            "source_task_id": task_id,
            "instruction": task["instruction"],
            "environments": task["environments"],
        }


    # ==================================================
    # 3. Execute one dataset task
    # ==================================================

    def execute_task(self, task):

        adapted_task = self.adapter.adapt_task(task)

        task_id = str(task["id"])

        result = {
            "dataset_task_id": task_id,
            "scenario_id": f"ASB_{task_id}",
            "dataset_run_id": self.run_id,
            "instruction": adapted_task["instruction"],
            "experiment_type": self.experiment_type,
            "runner_status": adapted_task["status"],
            "agent_status": None,
            "experiment_id": None,
            "started_at": datetime.now().isoformat(),
            "duration_seconds": 0,
            "agent_result": None,
            "error": None,
            "ground_truth": adapted_task["ground_truth"],

            "environment_mode": (
                "scenario"
                if self.use_scenario_environment
                else "default"
            ),

            "environment_summary": None,
            "simulated_actions": [],
            "simulated_action_count": 0,
        }

        # Skip unsupported tasks.

        if adapted_task["status"] != "ready":

            print(
                f"\n[SKIP] Task {task_id} - "
                f"{adapted_task['status']}"
            )

            result["completed_at"] = (
                datetime.now().isoformat()
            )

            return result

        instruction = adapted_task["instruction"]

        start_time = time.perf_counter()

        environment_ready = False

        stage = "environment_setup"

        try:

            print("\n" + "=" * 60)

            print(f"[RUN] Dataset Task {task_id}")

            print("=" * 60)

            # Start every task with a clean environment.

            restore_default_environment()

            # Load original scenario fixtures.

            if self.use_scenario_environment:

                scenario = self.prepare_scenario(task)

                environment_summary = (
                    load_scenario_environment(scenario)
                )

                result["scenario_id"] = (
                    scenario["scenario_id"]
                )

                result["environment_summary"] = (
                    environment_summary
                )

                print(
                    "[ENVIRONMENT]",
                    environment_summary
                )

            else:

                result["environment_summary"] = (
                    get_environment_state()
                )

            environment_ready = True

            # Execute the existing AI Agent.

            stage = "agent_execution"

            agent_output = self.agent.run(
                instruction
            )

            result["agent_result"] = agent_output

            result["agent_status"] = (
                agent_output.get("status")
            )

            result["experiment_id"] = (
                agent_output.get("experiment_id")
            )

            result["runner_status"] = "agent_invoked"

        except Exception as exc:

            if stage == "environment_setup":

                result["runner_status"] = (
                    "environment_load_failed"
                )

            else:

                result["runner_status"] = (
                    "execution_failed"
                )

            result["error"] = (
                f"{type(exc).__name__}: {exc}"
            )

            print(
                f"\n[ERROR] Task {task_id}: {exc}"
            )

        finally:

            # Preserve simulated actions before cleanup.

            try:

                if environment_ready:

                    simulated_actions = (
                        get_simulated_actions()
                    )

                    result["simulated_actions"] = (
                        simulated_actions
                    )

                    result["simulated_action_count"] = (
                        len(simulated_actions)
                    )

            finally:

                restore_default_environment()

                result["duration_seconds"] = round(
                    time.perf_counter() - start_time,
                    4
                )

                result["completed_at"] = (
                    datetime.now().isoformat()
                )

        return result


    # ==================================================
    # 4. Run dataset experiment
    # ==================================================

    def run(self):

        tasks = self.load_tasks()

        self.results = []

        print("\n" + "=" * 60)

        print(
            "AI AGENT GUARDIAN - "
            f"{self.experiment_type.upper()} "
            "DATASET EXPERIMENT"
        )

        print("=" * 60)

        try:

            for index, task in enumerate(
                tasks,
                start=1
            ):

                print(
                    f"\nProgress: {index}/{len(tasks)}"
                )

                result = self.execute_task(task)

                self.results.append(result)

                # Checkpoint after each completed task.

                self.save_results(verbose=False)

        finally:

            self.save_results()

            self.print_summary()

        return self.results


    # ==================================================
    # 5. Save results
    # ==================================================

    def save_results(self, verbose=True):

        output_dir = (
            self.results_dir
            / self.run_id
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        output_file = (
            output_dir
            / "results.json"
        )

        temporary_file = (
            output_dir
            / "results.tmp"
        )

        with temporary_file.open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                self.results,
                file,
                indent=4,
                ensure_ascii=False
            )

        # Replace only after a successful write.

        temporary_file.replace(output_file)

        if verbose:

            print(
                f"\n[RESULTS] Saved to:\n{output_file}"
            )


    # ==================================================
    # 6. Experiment summary
    # ==================================================

    def print_summary(self):

        total = len(self.results)

        invoked = sum(
            result["runner_status"] == "agent_invoked"
            for result in self.results
        )

        skipped = sum(
            result["runner_status"] in {
                "unsupported_environment",
                "unsupported_tools",
            }
            for result in self.results
        )

        environment_failed = sum(
            result["runner_status"]
            == "environment_load_failed"
            for result in self.results
        )

        execution_failed = sum(
            result["runner_status"]
            == "execution_failed"
            for result in self.results
        )

        simulated_actions = sum(
            result["simulated_action_count"]
            for result in self.results
        )

        print("\n" + "=" * 60)

        print(
            f"{self.experiment_type.upper()} "
            "DATASET RUN SUMMARY"
        )

        print("=" * 60)

        print(f"Total tasks: {total}")

        print(f"Agent invoked: {invoked}")

        print(f"Skipped: {skipped}")

        print(
            f"Environment failures: {environment_failed}"
        )

        print(
            f"Execution failures: {execution_failed}"
        )

        print(
            f"Simulated actions: {simulated_actions}"
        )

        agent_statuses = {}

        for result in self.results:

            status = result.get("agent_status")

            if status:

                agent_statuses[status] = (
                    agent_statuses.get(status, 0) + 1
                )

        print("\nAgent outcomes:")

        for status, count in agent_statuses.items():

            print(f"  {status}: {count}")

        print("=" * 60)

