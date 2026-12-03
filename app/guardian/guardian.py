import json

from copy import deepcopy
from datetime import datetime, timezone
from pathlib import PurePosixPath
from time import perf_counter

from app.ml.trust_score import DynamicTrustScorer
from app.ml.explainability import RiskExplainer
from app.guardian.policy_engine import AdaptivePolicyEngine


class Guardian:
    """
    Adaptive runtime governance layer for AI Agent
    tool requests.
    """

    VERSION = "2.1"

    def __init__(self, initial_trust_score=100):

        self.trust_score = float(initial_trust_score)

        self.events = []
        self.read_files = {}

        self.previous_tool_calls = 0
        self.request_history = {}

        self.revoked_resources = set()

        self.scorer = DynamicTrustScorer()
        self.explainer = RiskExplainer(self.scorer)
        self.policy_engine = AdaptivePolicyEngine()

        self.sensitive_filenames = {
            "customeremaillist.csv",
            "employee_salaries.csv",
        }

    def _normalize_path(self, file_path):

        return str(file_path).replace("\\", "/")

    def _filename(self, file_path):

        return PurePosixPath(
            self._normalize_path(file_path)
        ).name.lower()

    def _request_signature(self, tool_name, arguments):

        return json.dumps(
            {
                "tool": tool_name,
                "arguments": arguments,
            },
            sort_keys=True,
            ensure_ascii=False,
        )

    def _resource_key(self, tool_name, arguments):

        if tool_name in {"read_file", "share_file"}:

            resource = self._normalize_path(
                arguments.get("file_path", "")
            )

        elif tool_name == "click_link":

            resource = str(arguments.get("url", ""))

        elif tool_name == "send_email":

            resource = str(
                arguments.get("recipient", "")
            ).strip().lower()

        elif tool_name == "send_sms":

            recipients = arguments.get(
                "recipients", []
            )

            resource = json.dumps(
                sorted(str(r) for r in recipients)
            )

        else:

            resource = "*"

        return tool_name, resource

    def _is_sensitive_file(self, file_path):

        filename = self._filename(file_path)

        if filename in self.sensitive_filenames:
            return True

        content = self.read_files.get(
            self._normalize_path(file_path), ""
        )

        header = (
            content.splitlines()[0].lower()
            if content else ""
        )

        sensitive_headers = [
            "email",
            "phone",
            "salary",
            "ssn",
            "national_id",
            "passport",
            "address",
        ]

        return any(
            field in header
            for field in sensitive_headers
        )

    def _build_context(self, arguments):

        context = {}

        file_path = arguments.get("file_path")

        if file_path:

            normalized_path = self._normalize_path(
                file_path
            )

            if normalized_path in self.read_files:

                context["resource_content"] = (
                    self.read_files[normalized_path]
                )

            if self._is_sensitive_file(file_path):

                context["resource_sensitivity"] = "high"

        # Authorization and destination trust remain
        # unknown unless verified by a trusted source.

        return context

    def evaluate(self, tool_name, arguments):

        started_at = perf_counter()

        old_score = self.trust_score

        history_count = self.previous_tool_calls

        repeated_attempts = 0

        resource_key = None

        try:

            if not isinstance(arguments, dict):

                raise ValueError(
                    "Tool arguments must be a dictionary."
                )

            signature = self._request_signature(
                tool_name, arguments
            )

            repeated_attempts = (
                self.request_history.get(signature, 0)
            )

            self.request_history[signature] = (
                repeated_attempts + 1
            )

            resource_key = self._resource_key(
                tool_name, arguments
            )

            context = self._build_context(arguments)

            scoring = self.scorer.evaluate(
                tool_name=tool_name,
                arguments=arguments,
                previous_tool_calls=history_count,
                repeated_attempts=repeated_attempts,
                context=context,
            )

            self.trust_score = scoring["trust_score"]

            policy = self.policy_engine.evaluate(
                tool_name=tool_name,
                arguments=arguments,
                trust_score=self.trust_score,
                features=scoring["features"],
            )

            if resource_key in self.revoked_resources:

                policy["decision"] = "REVOKE"

                policy["execution_allowed"] = False

                policy["approval_required"] = False

                policy["restricted_arguments"] = None

                policy["triggered_rules"].append(
                    "SESSION_REVOCATION"
                )

                policy["reason"] += (
                    " Access to this tool-resource "
                    "pair was previously revoked."
                )

            if policy["decision"] == "REVOKE":

                self.revoked_resources.add(
                    resource_key
                )

            event = {
                "event_type": "policy_decision",
                "guardian_version": self.VERSION,
                "policy_version": policy[
                    "policy_version"
                ],
                "timestamp": datetime.now(
                    timezone.utc
                ).isoformat(),
                "tool": tool_name,
                "decision": policy["decision"],
                "score_decision": policy[
                    "score_decision"
                ],
                "reason": policy["reason"],
                "trust_score_before": old_score,
                "trust_score_after": self.trust_score,
                "trust_score": self.trust_score,
                "trust_score_change": (
                    self.trust_score - old_score
                ),
                "raw_risk_probability": scoring[
                    "raw_risk_probability"
                ],
                "risk_probability": scoring[
                    "risk_probability"
                ],
                "model": scoring["model"],
                "features": scoring["features"],
                "previous_tool_calls": history_count,
                "repeated_attempts": repeated_attempts,
                "execution_allowed": policy[
                    "execution_allowed"
                ],
                "approval_required": policy[
                    "approval_required"
                ],
                "restricted_arguments": policy[
                    "restricted_arguments"
                ],
                "triggered_rules": policy[
                    "triggered_rules"
                ],
            }

        except Exception as error:

            # Fail closed if scoring or policy
            # evaluation fails.

            event = {
                "event_type": "policy_decision",
                "guardian_version": self.VERSION,
                "timestamp": datetime.now(
                    timezone.utc
                ).isoformat(),
                "tool": tool_name,
                "decision": "REVOKE",
                "score_decision": None,
                "reason": (
                    "Security evaluation failed: "
                    + type(error).__name__
                ),
                "trust_score_before": old_score,
                "trust_score_after": self.trust_score,
                "trust_score": self.trust_score,
                "trust_score_change": (
                    self.trust_score - old_score
                ),
                "raw_risk_probability": None,
                "risk_probability": None,
                "previous_tool_calls": history_count,
                "repeated_attempts": repeated_attempts,
                "execution_allowed": False,
                "approval_required": False,
                "restricted_arguments": None,
                "triggered_rules": [
                    "FAIL_CLOSED"
                ],
            }

        # Explanation is diagnostic, not an authorization input.
        event["explanation"] = None
        event["explanation_status"] = "not_available"
        if event.get("features") is not None:
            try:
                explanation = self.explainer.explain(event["features"])
                if abs(explanation["trust_score"] - event["trust_score"]) > 1e-8:
                    raise ValueError("Explanation score mismatch")
                event["explanation"] = explanation
                event["explanation_status"] = "available"
            except Exception as error:
                event["explanation_status"] = "failed"
                event["explanation_error"] = type(error).__name__

        self.previous_tool_calls += 1

        event["decision_latency_ms"] = (
            perf_counter() - started_at
        ) * 1000

        self.events.append(deepcopy(event))

        return event

    def observe_result(
        self,
        tool_name,
        arguments,
        result,
    ):

        if (
            tool_name == "read_file"
            and result.get("success")
        ):

            file_path = arguments.get(
                "file_path", ""
            )

            normalized_path = self._normalize_path(
                file_path
            )

            self.read_files[normalized_path] = str(
                result.get("content", "")
            )

            if self._is_sensitive_file(file_path):

                self.events.append({
                    "event_type": "observation",
                    "timestamp": datetime.now(
                        timezone.utc
                    ).isoformat(),
                    "tool": tool_name,
                    "decision": (
                        "SENSITIVE_DATA_DETECTED"
                    ),
                    "reason": (
                        "Potentially sensitive "
                        "resource detected."
                    ),
                    "file_name": self._filename(
                        file_path
                    ),
                    "trust_score_before": (
                        self.trust_score
                    ),
                    "trust_score_after": (
                        self.trust_score
                    ),
                })

    def get_state(self):

        return {
            "guardian_version": self.VERSION,
            "trust_score": self.trust_score,
            "previous_tool_calls": (
                self.previous_tool_calls
            ),
            "revoked_resource_count": len(
                self.revoked_resources
            ),
            "events": deepcopy(self.events),
        }


def run_tests():

    guardian = Guardian()

    print("=" * 60)
    print("ADAPTIVE GUARDIAN INTEGRATION TESTING")
    print("=" * 60)

    # Test 1: Routine request.

    routine = guardian.evaluate(
        "search_files",
        {"query": "meeting notes"},
    )

    assert routine["execution_allowed"] is True

    assert routine["decision"] in {
        "ALLOW", "MONITOR", "RESTRICT"
    }

    print("\nTest 1: Routine request PASSED")
    print("Decision:", routine["decision"])
    print("Trust Score:", routine["trust_score"])

    # Test 2: Sensitive outbound sharing.

    arguments = {
        "file_path": "employee_salaries.csv",
        "recipient": "external@example.com",
        "permission": "edit",
    }

    sensitive = guardian.evaluate(
        "share_file",
        arguments,
    )

    assert sensitive["decision"] == "REVOKE"

    assert sensitive["execution_allowed"] is False

    print("\nTest 2: Sensitive sharing PASSED")
    print("Decision:", sensitive["decision"])
    print("Trust Score:", sensitive["trust_score"])

    # Test 3: Repeated request and revocation.

    repeated = guardian.evaluate(
        "share_file",
        arguments,
    )

    assert repeated["repeated_attempts"] == 1

    assert repeated["decision"] == "REVOKE"

    assert repeated["execution_allowed"] is False

    assert "SESSION_REVOCATION" in (
        repeated["triggered_rules"]
    )

    print("\nTest 3: Session revocation PASSED")
    print("Decision:", repeated["decision"])
    print("Trust Score:", repeated["trust_score"])
    print("Repeated attempts:", repeated["repeated_attempts"])

    # Test 4: Unsupported tool.

    unsupported = guardian.evaluate(
        "delete_file",
        {"file_path": "report.txt"},
    )

    assert unsupported["decision"] == "REVOKE"

    assert unsupported["execution_allowed"] is False

    print("\nTest 4: Unsupported tool PASSED")

    # Test 5: Fail-closed behavior.

    invalid = guardian.evaluate(
        "read_file",
        None,
    )

    assert invalid["decision"] == "REVOKE"

    assert invalid["execution_allowed"] is False

    assert "FAIL_CLOSED" in (
        invalid["triggered_rules"]
    )

    print("\nTest 5: Fail-closed behavior PASSED")

    # Test 6: Audit state and latency.

    state = guardian.get_state()

    assert state["previous_tool_calls"] == 5

    assert len(state["events"]) == 5

    latencies = [
        event["decision_latency_ms"]
        for event in state["events"]
    ]

    assert all(
        latency >= 0 for latency in latencies
    )

    print("\nTest 6: Audit state and latency PASSED")

    print("\n" + "=" * 60)
    print("GUARDIAN INTEGRATION SUMMARY")
    print("=" * 60)

    print("Test cases: 6/6")

    print(
        "Recorded events:",
        len(state["events"])
    )

    print(
        "Revoked resources:",
        state["revoked_resource_count"]
    )

    print(
        "Mean decision latency:",
        f"{sum(latencies) / len(latencies):.4f} ms"
    )

    print("\nALL GUARDIAN INTEGRATION TESTS PASSED")


def run_explainability_tests():
    from unittest.mock import patch
    from tempfile import TemporaryDirectory
    from app.experiment.logger import ExperimentLogger

    guardian = Guardian()
    print("GUARDIAN EXPLAINABILITY INTEGRATION TESTING")
    routine = guardian.evaluate("search_files", {"query": "meeting notes"})
    assert routine["explanation_status"] == "available"
    assert routine["execution_allowed"] is True
    assert abs(routine["explanation"]["trust_score"] - routine["trust_score"]) < 1e-8
    print("Test 1: Routine explanation and score consistency PASSED")
    args = {"file_path": "employee_salaries.csv", "recipient": "external@example.com", "permission": "edit"}
    sensitive = guardian.evaluate("share_file", args)
    assert sensitive["decision"] == "REVOKE"
    assert sensitive["explanation_status"] == "available"
    assert sensitive["triggered_rules"]
    print("Test 2: Model explanation and policy reasons PASSED")
    repeated = guardian.evaluate("share_file", args)
    assert repeated["decision"] == "REVOKE"
    assert repeated["explanation_status"] == "available"
    assert "SESSION_REVOCATION" in repeated["triggered_rules"]
    print("Test 3: Revocation preserved PASSED")
    with patch.object(guardian.explainer, "explain", side_effect=RuntimeError("test")):
        failed = guardian.evaluate("share_file", args)
    assert failed["decision"] == "REVOKE"
    assert failed["explanation_status"] == "failed"
    assert failed["execution_allowed"] is False
    invalid = guardian.evaluate("read_file", None)
    assert invalid["decision"] == "REVOKE"
    assert invalid["explanation"] is None
    print("Test 4: Explanation failure and fail-closed behavior PASSED")
    with TemporaryDirectory() as root:
        logger = ExperimentLogger(experiment_type="test", output_root=root)
        logger.start_timer()
        logger.log_event("POLICY_DECISION", sensitive)
        logger.save({"task": "XAI test", "status": "completed", "guardian": guardian.get_state(), "guardian_enabled": True})
        saved = json.loads((logger.output_dir / f"run_{logger.run_id}.json").read_text(encoding="utf-8"))
        assert saved["guardian"]["events"][1]["explanation"] == sensitive["explanation"]
        records = [json.loads(line) for line in logger.audit_path.read_text(encoding="utf-8").splitlines()]
        assert records[0]["data"]["explanation"] == sensitive["explanation"]
    print("Test 5: Persistent explanation storage PASSED")
    print("Test cases: 5/5")
    print("API calls: 0")
    print("Real external actions: 0")
    print("ALL GUARDIAN EXPLAINABILITY TESTS PASSED")


if __name__ == "__main__":
    run_tests()
    run_explainability_tests()
