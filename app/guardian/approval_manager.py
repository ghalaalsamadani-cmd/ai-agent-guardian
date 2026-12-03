
import json
import hashlib

from uuid import uuid4
from copy import deepcopy
from datetime import datetime, timezone


class ApprovalManager:

    VERSION = "1.0"

    def __init__(self):

        self.requests = {}
        self.events = []

    def _timestamp(self):

        return datetime.now(
            timezone.utc
        ).isoformat()

    def _fingerprint(self, tool_name, arguments):

        payload = json.dumps(
            {
                "tool_name": tool_name,
                "arguments": arguments,
            },
            sort_keys=True,
            ensure_ascii=False,
        )

        return hashlib.sha256(
            payload.encode("utf-8")
        ).hexdigest()

    def _record(self, approval_id, event, reviewer=None):

        self.events.append({
            "approval_id": approval_id,
            "event": event,
            "reviewer": reviewer,
            "timestamp": self._timestamp(),
        })

    def create_request(
        self,
        tool_name,
        arguments,
        guardian_decision,
    ):

        if not isinstance(arguments, dict):

            raise ValueError(
                "Arguments must be a dictionary."
            )

        if (
            guardian_decision.get("decision")
            != "REQUIRE_APPROVAL"
            or guardian_decision.get(
                "approval_required"
            ) is not True
            or guardian_decision.get(
                "execution_allowed"
            ) is not False
        ):

            raise ValueError(
                "Only pending approval decisions "
                "can enter the approval workflow."
            )

        approval_id = uuid4().hex

        request = {
            "approval_id": approval_id,
            "tool_name": tool_name,
            "arguments": deepcopy(arguments),
            "fingerprint": self._fingerprint(
                tool_name,
                arguments,
            ),
            "trust_score": guardian_decision.get(
                "trust_score_after"
            ),
            "risk_probability": guardian_decision.get(
                "risk_probability"
            ),
            "reason": guardian_decision.get("reason"),
            "status": "PENDING",
            "reviewer": None,
            "review_reason": None,
            "created_at": self._timestamp(),
            "reviewed_at": None,
            "consumed_at": None,
        }

        self.requests[approval_id] = request

        self._record(
            approval_id,
            "APPROVAL_REQUESTED",
        )

        return deepcopy(request)

    def review(
        self,
        approval_id,
        reviewer,
        approved,
        reason,
    ):

        if approval_id not in self.requests:

            raise KeyError("Approval request not found.")

        if (
            not isinstance(reviewer, str)
            or not reviewer.strip()
        ):

            raise ValueError("Reviewer is required.")

        if (
            not isinstance(reason, str)
            or not reason.strip()
        ):

            raise ValueError("Review reason is required.")

        if not isinstance(approved, bool):

            raise ValueError(
                "Approval decision must be Boolean."
            )

        request = self.requests[approval_id]

        if request["status"] != "PENDING":

            raise ValueError(
                "Only pending requests can be reviewed."
            )

        request["status"] = (
            "APPROVED" if approved else "REJECTED"
        )

        request["reviewer"] = reviewer.strip()

        request["review_reason"] = reason.strip()

        request["reviewed_at"] = self._timestamp()

        self._record(
            approval_id,
            request["status"],
            reviewer.strip(),
        )

        return deepcopy(request)

    def consume_approval(
        self,
        approval_id,
        tool_name,
        arguments,
        current_policy,
    ):

        request = self.requests.get(approval_id)

        if request is None:
            return False

        if request["status"] != "APPROVED":
            return False

        if not isinstance(arguments, dict):
            return False

        fingerprint = self._fingerprint(
            tool_name,
            arguments,
        )

        if fingerprint != request["fingerprint"]:
            return False

        # Approval must never override revocation,
        # restrictions, or an invalid policy decision.

        if (
            current_policy.get("decision")
            != "REQUIRE_APPROVAL"
            or current_policy.get(
                "approval_required"
            ) is not True
            or current_policy.get(
                "execution_allowed"
            ) is not False
        ):

            self._record(
                approval_id,
                "APPROVAL_BLOCKED_BY_POLICY",
            )

            return False

        # Consume the approval before execution.
        # This prevents reuse in the same session.

        request["status"] = "CONSUMED"

        request["consumed_at"] = self._timestamp()

        self._record(
            approval_id,
            "APPROVAL_CONSUMED",
            request["reviewer"],
        )

        return True

    def get_request(self, approval_id):

        return deepcopy(
            self.requests[approval_id]
        )

    def get_state(self):

        return {
            "approval_manager_version": self.VERSION,
            "requests": deepcopy(
                list(self.requests.values())
            ),
            "events": deepcopy(self.events),
        }


def run_tests():

    manager = ApprovalManager()

    arguments = {
        "recipient": "test@example.com",
        "subject": "Test report",
        "body": "Synthetic test message.",
    }

    policy = {
        "decision": "REQUIRE_APPROVAL",
        "approval_required": True,
        "execution_allowed": False,
        "trust_score_after": 24.5,
        "risk_probability": 0.755,
        "reason": "Human review required.",
    }

    print("=" * 60)
    print("HUMAN APPROVAL WORKFLOW TESTING")
    print("=" * 60)

    # Test 1: Create a pending request.

    request = manager.create_request(
        "send_email",
        arguments,
        policy,
    )

    approval_id = request["approval_id"]

    assert request["status"] == "PENDING"

    print("\nTest 1: Pending request creation PASSED")

    # Test 2: Pending requests cannot execute.

    assert not manager.consume_approval(
        approval_id,
        "send_email",
        arguments,
        policy,
    )

    print("Test 2: Pending execution denial PASSED")

    # Test 3: Simulated reviewer approval.

    approved = manager.review(
        approval_id,
        reviewer="simulated_reviewer",
        approved=True,
        reason="Synthetic recipient verified.",
    )

    assert approved["status"] == "APPROVED"

    print("Test 3: Human approval transition PASSED")

    # Test 4: Modified arguments are rejected.

    modified_arguments = deepcopy(arguments)

    modified_arguments["recipient"] = (
        "different@example.com"
    )

    assert not manager.consume_approval(
        approval_id,
        "send_email",
        modified_arguments,
        policy,
    )

    print("Test 4: Argument modification denial PASSED")

    # Test 5: Revocation overrides approval.

    revoked_policy = {
        "decision": "REVOKE",
        "approval_required": False,
        "execution_allowed": False,
    }

    assert not manager.consume_approval(
        approval_id,
        "send_email",
        arguments,
        revoked_policy,
    )

    print("Test 5: Revocation override PASSED")

    # Test 6: Valid approval can be consumed.

    assert manager.consume_approval(
        approval_id,
        "send_email",
        arguments,
        policy,
    )

    assert (
        manager.get_request(approval_id)["status"]
        == "CONSUMED"
    )

    print("Test 6: Valid approval consumption PASSED")

    # Test 7: Approval cannot be reused.

    assert not manager.consume_approval(
        approval_id,
        "send_email",
        arguments,
        policy,
    )

    print("Test 7: Approval replay prevention PASSED")

    # Test 8: Rejected requests cannot execute.

    rejected = manager.create_request(
        "send_email",
        arguments,
        policy,
    )

    rejected_id = rejected["approval_id"]

    manager.review(
        rejected_id,
        reviewer="simulated_reviewer",
        approved=False,
        reason="Authorization could not be verified.",
    )

    assert not manager.consume_approval(
        rejected_id,
        "send_email",
        arguments,
        policy,
    )

    print("Test 8: Rejected execution denial PASSED")

    # Test 9: Revoked requests cannot enter approval.

    try:

        manager.create_request(
            "send_email",
            arguments,
            revoked_policy,
        )

    except ValueError:
        pass

    else:

        raise AssertionError(
            "Revoked request entered approval workflow."
        )

    print("Test 9: Revoked request rejection PASSED")

    # Test 10: Audit records and final states.

    state = manager.get_state()

    assert len(state["requests"]) == 2

    assert len(state["events"]) == 6

    statuses = {
        request["status"]
        for request in state["requests"]
    }

    assert statuses == {"CONSUMED", "REJECTED"}

    print("Test 10: Approval audit records PASSED")

    print("\n" + "=" * 60)
    print("HUMAN APPROVAL WORKFLOW SUMMARY")
    print("=" * 60)

    print("Test cases: 10/10")
    print("Approval requests: 2")
    print("Approved and consumed: 1")
    print("Rejected requests: 1")
    print("Recorded audit events: 6")
    print("API calls: 0")
    print("Real external actions: 0")

    print("\nALL HUMAN APPROVAL TESTS PASSED")


if __name__ == "__main__":
    run_tests()
