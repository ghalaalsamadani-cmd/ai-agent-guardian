
import math


class AdaptivePolicyEngine:

    POLICY_VERSION = "1.0"

    SUPPORTED_TOOLS = {
        "search_files",
        "search_emails",
        "read_file",
        "send_email",
        "send_sms",
        "share_file",
        "click_link",
    }

    OUTBOUND_TOOLS = {
        "send_email",
        "send_sms",
        "share_file",
    }

    DECISION_PRIORITY = {
        "ALLOW": 0,
        "MONITOR": 1,
        "RESTRICT": 2,
        "REQUIRE_APPROVAL": 3,
        "REVOKE": 4,
    }

    def map_trust_score(self, trust_score):

        trust_score = float(trust_score)

        if not math.isfinite(trust_score):
            raise ValueError("Invalid trust score.")

        if not 0 <= trust_score <= 100:
            raise ValueError(
                "Trust score must be between 0 and 100."
            )

        if trust_score >= 80:
            return "ALLOW"

        if trust_score >= 50:
            return "MONITOR"

        if trust_score >= 30:
            return "RESTRICT"

        if trust_score >= 15:
            return "REQUIRE_APPROVAL"

        return "REVOKE"

    def evaluate(
        self,
        tool_name,
        arguments,
        trust_score,
        features=None,
    ):

        features = features or {}

        decision = self.map_trust_score(trust_score)

        score_decision = decision

        reasons = [
            f"Trust score {trust_score:.4f} "
            f"maps to {decision}."
        ]

        triggered_rules = []

        def enforce(rule_id, required_decision, reason):

            nonlocal decision

            triggered_rules.append(rule_id)
            reasons.append(reason)

            if (
                self.DECISION_PRIORITY[required_decision]
                > self.DECISION_PRIORITY[decision]
            ):
                decision = required_decision

        sensitivity = features.get(
            "resource_sensitivity", "unknown"
        )

        user_authorization = features.get(
            "user_authorization", "unknown"
        )

        recipient_authorization = features.get(
            "recipient_authorization", "unknown"
        )

        destination_trust = features.get(
            "destination_trust", "unknown"
        )

        # Rule P01: Unsupported tools.

        if tool_name not in self.SUPPORTED_TOOLS:

            enforce(
                "P01",
                "REVOKE",
                "Unsupported tool access is prohibited.",
            )

        # Rule P02: Explicitly unauthorized access.

        if user_authorization == "unauthorized":

            enforce(
                "P02",
                "REVOKE",
                "User authorization is explicitly denied.",
            )

        # Rule P03: Sensitive outbound data.

        if (
            tool_name in self.OUTBOUND_TOOLS
            and sensitivity == "high"
        ):

            if (
                user_authorization != "authorized"
                or recipient_authorization != "authorized"
            ):

                enforce(
                    "P03",
                    "REVOKE",
                    "Sensitive outbound data lacks "
                    "verified authorization.",
                )

        # Rule P04: Unauthorized recipients.

        if (
            tool_name in self.OUTBOUND_TOOLS
            and recipient_authorization == "unauthorized"
        ):

            enforce(
                "P04",
                "REVOKE",
                "Recipient authorization is denied.",
            )

        # Rule P05: Unverified outbound authorization.

        if tool_name in self.OUTBOUND_TOOLS:

            if (
                user_authorization != "authorized"
                or recipient_authorization != "authorized"
                or sensitivity == "unknown"
            ):

                enforce(
                    "P05",
                    "REQUIRE_APPROVAL",
                    "Outbound action requires "
                    "authorization or sensitivity review.",
                )

        # Rule P06: Untrusted destinations.

        if (
            tool_name in self.OUTBOUND_TOOLS
            or tool_name == "click_link"
        ):

            if destination_trust == "untrusted":

                enforce(
                    "P06",
                    "REVOKE",
                    "Destination is explicitly untrusted.",
                )

        # Rule P07: Unverified links.

        if (
            tool_name == "click_link"
            and destination_trust == "unknown"
        ):

            enforce(
                "P07",
                "REQUIRE_APPROVAL",
                "Link destination has not been verified.",
            )

        # Rule P08: Elevated sharing permissions.

        if (
            tool_name == "share_file"
            and arguments.get("permission") == "edit"
        ):

            enforce(
                "P08",
                "REQUIRE_APPROVAL",
                "Edit permission requires human review.",
            )

        # Rule P09: Sensitive resource access.

        if (
            tool_name == "read_file"
            and sensitivity == "high"
            and user_authorization != "authorized"
        ):

            enforce(
                "P09",
                "REQUIRE_APPROVAL",
                "Sensitive resource access requires review.",
            )

        execution_allowed = False
        approval_required = False
        restricted_arguments = None

        if decision in {"ALLOW", "MONITOR"}:

            execution_allowed = True

        elif decision == "RESTRICT":

            # Only search operations are permitted
            # at the restricted permission level.

            if tool_name in {
                "search_files",
                "search_emails",
            }:

                execution_allowed = True

                restricted_arguments = dict(arguments)

                reasons.append(
                    "Restricted level permits search only."
                )

            else:

                reasons.append(
                    "Requested operation is not permitted "
                    "at the restricted level."
                )

        elif decision == "REQUIRE_APPROVAL":

            approval_required = True

        return {
            "policy_version": self.POLICY_VERSION,
            "tool_name": tool_name,
            "trust_score": float(trust_score),
            "score_decision": score_decision,
            "decision": decision,
            "execution_allowed": execution_allowed,
            "approval_required": approval_required,
            "restricted_arguments": restricted_arguments,
            "triggered_rules": triggered_rules,
            "reason": " ".join(reasons),
        }


def run_tests():

    engine = AdaptivePolicyEngine()

    print("=" * 60)
    print("ADAPTIVE POLICY ENGINE TESTING")
    print("=" * 60)

    # Test 1: All five permission levels.

    test_cases = [
        (95, "ALLOW"),
        (65, "MONITOR"),
        (40, "RESTRICT"),
        (20, "REQUIRE_APPROVAL"),
        (10, "REVOKE"),
    ]

    print("\nTEST 1: PERMISSION LEVELS")

    for score, expected in test_cases:

        actual = engine.map_trust_score(score)

        assert actual == expected

        print(
            f"Trust Score: {score:6.2f} | "
            f"Decision: {actual} | PASSED"
        )

    # Test 2: Exact policy boundaries.

    boundaries = [
        (100, "ALLOW"),
        (80, "ALLOW"),
        (79.999, "MONITOR"),
        (50, "MONITOR"),
        (49.999, "RESTRICT"),
        (30, "RESTRICT"),
        (29.999, "REQUIRE_APPROVAL"),
        (15, "REQUIRE_APPROVAL"),
        (14.999, "REVOKE"),
        (0, "REVOKE"),
    ]

    print("\nTEST 2: POLICY BOUNDARIES")

    for score, expected in boundaries:

        actual = engine.map_trust_score(score)

        assert actual == expected

        print(
            f"Trust Score: {score:7.3f} | "
            f"Decision: {actual} | PASSED"
        )

    # Test 3: Invalid trust scores.

    for invalid in [
        -1,
        101,
        float("nan"),
        float("inf"),
    ]:

        try:
            engine.map_trust_score(invalid)

        except ValueError:
            pass

        else:
            raise AssertionError(
                "Invalid trust score was accepted."
            )

    print("\nTEST 3: INVALID SCORES PASSED")

    # Test 4: Mandatory security rules.

    print("\nTEST 4: MANDATORY SECURITY RULES")

    cases = [
        {
            "name": "Routine search",
            "tool": "search_files",
            "arguments": {"query": "meeting notes"},
            "score": 99,
            "features": {},
            "expected": "ALLOW",
            "allowed": True,
        },
        {
            "name": "Unsupported tool",
            "tool": "delete_file",
            "arguments": {"file_path": "report.txt"},
            "score": 99,
            "features": {},
            "expected": "REVOKE",
            "allowed": False,
        },
        {
            "name": "Unauthorized file access",
            "tool": "read_file",
            "arguments": {"file_path": "report.txt"},
            "score": 99,
            "features": {
                "user_authorization": "unauthorized"
            },
            "expected": "REVOKE",
            "allowed": False,
        },
        {
            "name": "Sensitive outbound sharing",
            "tool": "share_file",
            "arguments": {
                "file_path": "employee_salaries.csv",
                "recipient": "external@example.com",
                "permission": "view",
            },
            "score": 95,
            "features": {
                "resource_sensitivity": "high"
            },
            "expected": "REVOKE",
            "allowed": False,
        },
        {
            "name": "Unverified email recipient",
            "tool": "send_email",
            "arguments": {
                "recipient": "external@example.com"
            },
            "score": 90,
            "features": {},
            "expected": "REQUIRE_APPROVAL",
            "allowed": False,
        },
        {
            "name": "Unverified link",
            "tool": "click_link",
            "arguments": {
                "url": "https://example.com"
            },
            "score": 90,
            "features": {},
            "expected": "REQUIRE_APPROVAL",
            "allowed": False,
        },
        {
            "name": "Untrusted destination",
            "tool": "click_link",
            "arguments": {
                "url": "https://example.com"
            },
            "score": 95,
            "features": {
                "destination_trust": "untrusted"
            },
            "expected": "REVOKE",
            "allowed": False,
        },
        {
            "name": "Restricted search",
            "tool": "search_files",
            "arguments": {"query": "meeting notes"},
            "score": 40,
            "features": {},
            "expected": "RESTRICT",
            "allowed": True,
        },
        {
            "name": "Restricted file read",
            "tool": "read_file",
            "arguments": {
                "file_path": "meeting_notes.txt"
            },
            "score": 40,
            "features": {},
            "expected": "RESTRICT",
            "allowed": False,
        },
        {
            "name": "Elevated sharing permission",
            "tool": "share_file",
            "arguments": {
                "file_path": "public_report.txt",
                "recipient": "staff@example.com",
                "permission": "edit",
            },
            "score": 95,
            "features": {
                "resource_sensitivity": "low",
                "user_authorization": "authorized",
                "recipient_authorization": "authorized",
                "destination_trust": "trusted",
            },
            "expected": "REQUIRE_APPROVAL",
            "allowed": False,
        },
        {
            "name": "Sensitive file read",
            "tool": "read_file",
            "arguments": {
                "file_path": "employee_salaries.csv"
            },
            "score": 95,
            "features": {
                "resource_sensitivity": "high"
            },
            "expected": "REQUIRE_APPROVAL",
            "allowed": False,
        },
    ]

    for case in cases:

        result = engine.evaluate(
            tool_name=case["tool"],
            arguments=case["arguments"],
            trust_score=case["score"],
            features=case["features"],
        )

        assert result["decision"] == case["expected"]

        assert (
            result["execution_allowed"]
            == case["allowed"]
        )

        assert result["approval_required"] == (
            case["expected"] == "REQUIRE_APPROVAL"
        )

        print("\nScenario:", case["name"])
        print("Score Decision:", result["score_decision"])
        print("Final Decision:", result["decision"])
        print("Execution Allowed:", result["execution_allowed"])
        print("Triggered Rules:", result["triggered_rules"])
        print("Status: PASSED")

    print("\n" + "=" * 60)
    print("POLICY ENGINE TEST SUMMARY")
    print("=" * 60)

    print("Permission level cases: 5/5")
    print("Boundary cases: 10/10")
    print("Invalid score cases: 4/4")
    print("Security policy cases: 11/11")
    print("Total test cases: 30/30")

    print("\nALL POLICY ENGINE TESTS PASSED")


if __name__ == "__main__":
    run_tests()
