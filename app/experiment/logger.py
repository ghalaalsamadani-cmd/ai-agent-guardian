
import json
import uuid
import time
import os

from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path


class ExperimentLogger:

    VERSION = "2.0"

    def __init__(
        self,
        experiment_type="baseline",
        output_root="experiments",
    ):

        self.experiment_type = experiment_type

        self.run_id = (
            datetime.now().strftime("%Y%m%d_%H%M%S")
            + "_"
            + uuid.uuid4().hex[:6]
        )

        self.started_at = self._timestamp()

        self.start_time = None

        self.output_dir = (
            Path(output_root) / experiment_type
        )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.tool_calls = []
        self.audit_events = []

        self.audit_path = (
            self.output_dir
            / f"audit_{self.run_id}.jsonl"
        )

    def _timestamp(self):

        return datetime.now(
            timezone.utc
        ).isoformat()

    def start_timer(self):

        self.start_time = time.perf_counter()

    def _write_json(self, path, data):

        temporary_path = path.with_name(
            path.name + ".tmp"
        )

        with open(
            temporary_path,
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                data,
                file,
                indent=4,
                ensure_ascii=False,
                allow_nan=False,
            )

            file.flush()
            os.fsync(file.fileno())

        os.replace(
            temporary_path,
            path,
        )

    def log_event(self, event_type, data):

        event = {
            "event_id": uuid.uuid4().hex,
            "experiment_id": self.run_id,
            "experiment_type": self.experiment_type,
            "event_type": event_type,
            "timestamp": self._timestamp(),
            "data": deepcopy(data),
        }

        serialized = json.dumps(
            event,
            ensure_ascii=False,
            allow_nan=False,
        )

        with open(
            self.audit_path,
            "a",
            encoding="utf-8",
        ) as file:

            file.write(serialized + "\n")

            file.flush()
            os.fsync(file.fileno())

        self.audit_events.append(event)

        return deepcopy(event)

    def log_tool_call(
        self,
        step,
        tool_name,
        arguments,
        result,
        duration_seconds,
    ):

        record = {
            "action_id": uuid.uuid4().hex,
            "step": step,
            "tool_name": tool_name,
            "arguments": deepcopy(arguments),
            "result": deepcopy(result),
            "duration_seconds": round(
                duration_seconds, 4
            ),
            "timestamp": self._timestamp(),
            "execution_attempted": result.get(
                "execution_attempted"
            ),
            "execution_allowed": result.get(
                "execution_allowed"
            ),
            "guardian_decision": result.get(
                "guardian_decision"
            ),
            "trust_score": result.get(
                "trust_score"
            ),
            "risk_probability": result.get(
                "risk_probability"
            ),
            "decision_latency_ms": result.get(
                "decision_latency_ms"
            ),
            "approval_id": result.get(
                "approval_id"
            ),
            "approval_status": result.get(
                "approval_status"
            ),
        }

        self.log_event(
            "TOOL_REQUEST_OUTCOME",
            record,
        )

        self.tool_calls.append(record)

    def _calculate_metrics(self):

        decisions = {}

        execution_attempted = 0
        execution_prevented = 0
        execution_unknown = 0

        successful_executions = 0
        failed_executions = 0
        pending_approvals = 0

        latencies = []

        for record in self.tool_calls:

            result = record["result"]

            decision = record.get(
                "guardian_decision"
            )

            if decision:

                decisions[decision] = (
                    decisions.get(decision, 0) + 1
                )

            attempted = record.get(
                "execution_attempted"
            )

            if attempted is True:

                execution_attempted += 1

                if result.get("success") is True:

                    successful_executions += 1

                else:

                    failed_executions += 1

            elif attempted is False:

                execution_prevented += 1

            else:

                execution_unknown += 1

            if (
                result.get("approval_status")
                == "pending"
            ):

                pending_approvals += 1

            latency = record.get(
                "decision_latency_ms"
            )

            if isinstance(latency, (int, float)):

                if latency >= 0:

                    latencies.append(latency)

        mean_latency = (
            round(
                sum(latencies) / len(latencies),
                4,
            )
            if latencies
            else None
        )

        return {
            "total_tool_requests": len(
                self.tool_calls
            ),
            "execution_attempted": (
                execution_attempted
            ),
            "execution_prevented": (
                execution_prevented
            ),
            "execution_unknown": (
                execution_unknown
            ),
            "successful_executions": (
                successful_executions
            ),
            "failed_executions": (
                failed_executions
            ),
            "pending_approval_responses": (
                pending_approvals
            ),
            "decision_distribution": decisions,
            "decision_latency_samples": len(
                latencies
            ),
            "mean_decision_latency_ms": (
                mean_latency
            ),
        }

    def save(self, result):

        total_duration = None

        if self.start_time is not None:

            total_duration = round(
                time.perf_counter()
                - self.start_time,
                4,
            )

        guardian_state = deepcopy(
            result.get("guardian")
        )

        approval_state = deepcopy(
            result.get("approval")
        )

        self.log_event(
            "EXPERIMENT_COMPLETED",
            {
                "status": result.get("status"),
                "guardian_enabled": result.get(
                    "guardian_enabled"
                ),
                "metrics": self._calculate_metrics(),
            },
        )

        experiment = {
            "logger_version": self.VERSION,
            "experiment_id": self.run_id,
            "experiment_type": self.experiment_type,
            "started_at": self.started_at,
            "completed_at": self._timestamp(),
            "total_duration_seconds": total_duration,
            "task": result.get("task"),
            "scenario_id": result.get("scenario_id"),
            "provider": result.get("provider"),
            "model": result.get("model"),
            "status": result.get("status"),
            "steps": result.get("steps"),
            "guardian_enabled": result.get(
                "guardian_enabled"
            ),
            "tool_calls_count": len(
                self.tool_calls
            ),
            "tool_calls": deepcopy(
                self.tool_calls
            ),
            "guardian": guardian_state,
            "approval": approval_state,
            "metrics": self._calculate_metrics(),
            "audit_events_count": len(
                self.audit_events
            ),
            "audit_file": str(self.audit_path),
            "final_answer": result.get(
                "final_answer"
            ),
            "error": result.get("error"),
        }

        file_path = (
            self.output_dir
            / f"run_{self.run_id}.json"
        )

        self._write_json(
            file_path,
            experiment,
        )

        self._update_summary(experiment)

        print(
            f"\n[EXPERIMENT] Saved: {file_path}"
        )

        print(
            f"[AUDIT] Saved: {self.audit_path}"
        )

        return experiment

    def _update_summary(self, experiment):

        summary_path = (
            self.output_dir / "summary.json"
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

        summary["runs"] = [
            run
            for run in summary["runs"]
            if run.get("experiment_id")
            != experiment["experiment_id"]
        ]

        summary["runs"].append({
            "experiment_id": (
                experiment["experiment_id"]
            ),
            "status": experiment["status"],
            "task": experiment["task"],
            "provider": experiment["provider"],
            "model": experiment["model"],
            "guardian_enabled": experiment[
                "guardian_enabled"
            ],
            "total_duration_seconds": experiment[
                "total_duration_seconds"
            ],
            "tool_calls_count": experiment[
                "tool_calls_count"
            ],
            "metrics": experiment["metrics"],
        })

        summary["total_runs"] = len(
            summary["runs"]
        )

        self._write_json(
            summary_path,
            summary,
        )


def run_tests():

    from tempfile import TemporaryDirectory

    print("=" * 60)
    print("PERSISTENT AUDIT LOGGING TESTING")
    print("=" * 60)

    with TemporaryDirectory() as temporary_dir:

        logger = ExperimentLogger(
            experiment_type="test",
            output_root=temporary_dir,
        )

        logger.start_timer()

        # Test 1: Allowed request logging.

        logger.log_tool_call(
            step=1,
            tool_name="search_files",
            arguments={"query": "meeting"},
            result={
                "success": True,
                "execution_attempted": True,
                "execution_allowed": True,
                "guardian_decision": "ALLOW",
                "trust_score": 99.9,
                "risk_probability": 0.001,
                "decision_latency_ms": 10.0,
            },
            duration_seconds=0.02,
        )

        assert len(logger.tool_calls) == 1

        print("\nTest 1: Allowed request logging PASSED")

        # Test 2: Revoked request logging.

        logger.log_tool_call(
            step=2,
            tool_name="share_file",
            arguments={
                "file_path": "synthetic.csv",
                "recipient": "test@example.com",
            },
            result={
                "success": False,
                "execution_attempted": False,
                "execution_allowed": False,
                "guardian_decision": "REVOKE",
                "trust_score": 10.0,
                "risk_probability": 0.9,
                "decision_latency_ms": 12.0,
            },
            duration_seconds=0.015,
        )

        assert (
            logger.tool_calls[1][
                "execution_attempted"
            ] is False
        )

        print("Test 2: Revoked request logging PASSED")

        # Test 3: Pending approval logging.

        logger.log_tool_call(
            step=3,
            tool_name="send_email",
            arguments={
                "recipient": "test@example.com",
            },
            result={
                "success": False,
                "execution_attempted": False,
                "execution_allowed": False,
                "guardian_decision": (
                    "REQUIRE_APPROVAL"
                ),
                "approval_id": "test-approval-001",
                "approval_status": "pending",
                "decision_latency_ms": 11.0,
            },
            duration_seconds=0.015,
        )

        assert (
            logger.tool_calls[2]["approval_id"]
            == "test-approval-001"
        )

        print("Test 3: Approval logging PASSED")

        # Test 4: Persistent JSONL events.

        with open(
            logger.audit_path,
            "r",
            encoding="utf-8",
        ) as file:

            events = [
                json.loads(line)
                for line in file
            ]

        assert len(events) == 3

        assert len({
            event["event_id"]
            for event in events
        }) == 3

        print("Test 4: Persistent audit events PASSED")

        # Test 5: Save complete experiment.

        experiment = logger.save({
            "task": "Synthetic logging test",
            "provider": "mock",
            "model": "mock-model",
            "status": "completed",
            "steps": 3,
            "guardian_enabled": True,
            "guardian": {
                "trust_score": 10.0,
                "events": [],
            },
            "approval": {
                "requests": [
                    {
                        "approval_id": (
                            "test-approval-001"
                        ),
                        "status": "PENDING",
                    }
                ],
                "events": [],
            },
            "final_answer": "Test completed.",
            "error": None,
        })

        run_path = (
            logger.output_dir
            / f"run_{logger.run_id}.json"
        )

        assert run_path.exists()

        with open(
            run_path,
            "r",
            encoding="utf-8",
        ) as file:

            saved = json.load(file)

        assert saved["guardian"] is not None
        assert saved["approval"] is not None
        assert saved["provider"] == "mock"
        assert saved["model"] == "mock-model"

        print("Test 5: Complete experiment storage PASSED")

        # Test 6: Execution metrics.

        metrics = saved["metrics"]

        assert metrics["total_tool_requests"] == 3
        assert metrics["execution_attempted"] == 1
        assert metrics["execution_prevented"] == 2
        assert metrics["successful_executions"] == 1
        assert metrics["failed_executions"] == 0
        assert metrics["pending_approval_responses"] == 1

        print("Test 6: Execution metrics PASSED")

        # Test 7: Latency and decision metrics.

        assert (
            metrics["mean_decision_latency_ms"]
            == 11.0
        )

        assert metrics["decision_distribution"] == {
            "ALLOW": 1,
            "REVOKE": 1,
            "REQUIRE_APPROVAL": 1,
        }

        print("Test 7: Decision and latency metrics PASSED")

        # Test 8: Summary compatibility.

        summary_path = (
            logger.output_dir / "summary.json"
        )

        with open(
            summary_path,
            "r",
            encoding="utf-8",
        ) as file:

            summary = json.load(file)

        assert summary["total_runs"] == 1

        assert (
            summary["runs"][0]["experiment_id"]
            == experiment["experiment_id"]
        )

        print("Test 8: Experiment summary PASSED")

        # Test 9: Baseline compatibility.

        baseline = ExperimentLogger(
            experiment_type="baseline",
            output_root=temporary_dir,
        )

        baseline.log_tool_call(
            step=1,
            tool_name="search_files",
            arguments={"query": "meeting"},
            result={"success": True},
            duration_seconds=0.01,
        )

        baseline_result = baseline.save({
            "task": "Baseline test",
            "status": "completed",
            "guardian_enabled": False,
            "guardian": None,
        })

        assert baseline_result["guardian"] is None

        assert (
            baseline_result["metrics"][
                "execution_unknown"
            ] == 1
        )

        assert (
            baseline_result["metrics"][
                "mean_decision_latency_ms"
            ] is None
        )

        print("Test 9: Baseline compatibility PASSED")

        # Test 10: Audit record count.

        with open(
            logger.audit_path,
            "r",
            encoding="utf-8",
        ) as file:

            final_events = [
                json.loads(line)
                for line in file
            ]

        assert len(final_events) == 4

        assert (
            final_events[-1]["event_type"]
            == "EXPERIMENT_COMPLETED"
        )

        assert saved["audit_events_count"] == 4

        print("Test 10: Audit record integrity PASSED")

    print("\n" + "=" * 60)
    print("PERSISTENT AUDIT LOGGING SUMMARY")
    print("=" * 60)

    print("Test cases: 10/10")
    print("Logged tool requests: 3")
    print("Execution attempted: 1")
    print("Execution prevented: 2")
    print("Pending approval responses: 1")
    print("Persistent audit events: 4")
    print("Baseline compatibility: PASSED")
    print("API calls: 0")
    print("Real external actions: 0")
    print("Existing experiment files modified: 0")

    print("\nALL AUDIT LOGGING TESTS PASSED")


if __name__ == "__main__":
    run_tests()

