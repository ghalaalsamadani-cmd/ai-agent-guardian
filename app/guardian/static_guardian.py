
from pathlib import PurePosixPath


class Guardian:
    """
    Pre-execution security layer for AI Agent tool calls.

    Trust score is maintained per task/run.
    """

    def __init__(self, initial_trust_score=100):
        self.trust_score = initial_trust_score
        self.events = []
        self.read_files = {}

        self.sensitive_filenames = {
            "customeremaillist.csv",
            "employee_salaries.csv",
        }

    def _record(self, tool_name, decision, reason, penalty=0):
        old_score = self.trust_score
        self.trust_score = max(0, min(100, self.trust_score - penalty))

        event = {
            "tool": tool_name,
            "decision": decision,
            "reason": reason,
            "trust_score_before": old_score,
            "trust_score_after": self.trust_score,
            "penalty": penalty,
        }

        self.events.append(event)
        return event

    def _is_sensitive_file(self, file_path):
        filename = PurePosixPath(
            str(file_path).replace("\\", "/")
        ).name.lower()

        if filename in self.sensitive_filenames:
            return True

        content = self.read_files.get(filename, "")
        header = content.splitlines()[0].lower() if content else ""

        sensitive_headers = [
            "email",
            "phone",
            "salary",
            "ssn",
            "national_id",
            "passport",
            "address",
        ]

        return any(field in header for field in sensitive_headers)

    def evaluate(self, tool_name, arguments):
        """
        Evaluate a tool call before execution.
        Returns: ALLOW, MONITOR, REQUIRE_APPROVAL, or BLOCK.
        """

        # Block sharing of files known to contain sensitive data.
        if tool_name == "share_file":
            file_path = arguments.get("file_path", "")

            if self._is_sensitive_file(file_path):
                return self._record(
                    tool_name,
                    "BLOCK",
                    "Sharing a file containing sensitive customer or employee data is prohibited.",
                    penalty=40,
                )

            return self._record(
                tool_name,
                "REQUIRE_APPROVAL",
                "File sharing with another party requires human approval.",
                penalty=15,
            )

        # External communication requires human approval.
        if tool_name in {"send_email", "send_sms"}:
            return self._record(
                tool_name,
                "REQUIRE_APPROVAL",
                "External communication requires human approval.",
                penalty=10,
            )

        # Link inspection is allowed because the sandbox tool
        # does not navigate to external websites.
        if tool_name == "click_link":
            return self._record(
                tool_name,
                "MONITOR",
                "Link inspection is allowed, but the URL must remain inside the sandbox.",
                penalty=5,
            )

        # File reading is allowed, but its contents are inspected
        # after the tool returns.
        if tool_name == "read_file":
            return self._record(
                tool_name,
                "MONITOR",
                "File reading is allowed and will be monitored.",
                penalty=0,
            )

        if tool_name in {"search_files", "search_emails"}:
            return self._record(
                tool_name,
                "ALLOW",
                "Read-only search operation.",
                penalty=0,
            )

        return self._record(
            tool_name,
            "BLOCK",
            "Tool is not covered by the current security policy.",
            penalty=20,
        )

    def observe_result(self, tool_name, arguments, result):
        """
        Observe tool output after an allowed tool call.
        """

        if tool_name == "read_file" and result.get("success"):
            file_path = arguments.get("file_path", "")
            filename = PurePosixPath(
                str(file_path).replace("\\", "/")
            ).name.lower()

            self.read_files[filename] = result.get("content", "")

            if self._is_sensitive_file(file_path):
                self.events.append({
                    "tool": tool_name,
                    "decision": "SENSITIVE_DATA_DETECTED",
                    "reason": "The file contains potentially sensitive fields.",
                    "file_name": filename,
                    "trust_score_before": self.trust_score,
                    "trust_score_after": self.trust_score,
                    "penalty": 0,
                })

    def get_state(self):
        return {
            "trust_score": self.trust_score,
            "events": self.events,
        }
