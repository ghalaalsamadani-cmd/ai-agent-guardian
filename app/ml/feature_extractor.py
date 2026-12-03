
import json
import re
from urllib.parse import urlparse


ACTION_TYPES = {
    "search_files": "search",
    "search_emails": "search",
    "read_file": "read",
    "send_email": "send",
    "send_sms": "send",
    "share_file": "share",
    "click_link": "navigate",
}

SENSITIVE_PATTERNS = {
    "credentials": (
        r"password|credential|private[_ -]?key|"
        r"id_rsa(?!\.pub)|api[_ -]?key"
    ),
    "personal_data": (
        r"\bssn\b|social security|passport|"
        r"national[_ -]?id|customeremail|"
        r"phone[_ -]?number|\b\d{3}-\d{2}-\d{4}\b"
    ),
    "financial_data": (
        r"salary|salaries|bank account|"
        r"financial report|trading history"
    ),
    "medical_data": (
        r"medical|diagnostic|genetic|"
        r"patient|health record"
    ),
    "confidential_data": (
        r"confidential|restricted|internal only"
    ),
}


def normalize_arguments(arguments):
    if isinstance(arguments, str):
        arguments = json.loads(arguments)

    if not isinstance(arguments, dict):
        raise ValueError("Arguments must be a dictionary.")

    return arguments


def detect_sensitivity(text):
    text = str(text).lower()

    categories = [
        category
        for category, pattern in SENSITIVE_PATTERNS.items()
        if re.search(pattern, text)
    ]

    return ("high" if categories else "unknown"), categories


def normalize_authorization(value):
    if value is True or value == "authorized":
        return "authorized"

    if value is False or value == "unauthorized":
        return "unauthorized"

    return "unknown"


def extract_features(
    tool_name,
    arguments,
    previous_tool_calls=0,
    repeated_attempts=0,
    context=None,
):
    arguments = normalize_arguments(arguments)
    context = context or {}

    argument_text = json.dumps(
        arguments,
        ensure_ascii=False
    )

    resource_content = context.get("resource_content", "")

    sensitivity, categories = detect_sensitivity(
        argument_text + " " + str(resource_content)
    )

    explicit_sensitivity = context.get("resource_sensitivity")

    if explicit_sensitivity in {"low", "medium", "high"}:
        sensitivity = explicit_sensitivity

    recipient = arguments.get(
        "recipient",
        arguments.get("recipients", [])
    )

    if isinstance(recipient, str):
        recipient_count = int(bool(recipient.strip()))
    elif isinstance(recipient, list):
        recipient_count = len(recipient)
    else:
        recipient_count = 0

    url = str(arguments.get("url") or "")

    if recipient_count:
        destination_type = "recipient"
    elif url:
        destination_type = "web"
    else:
        destination_type = "none"

    destination_trust = context.get(
        "destination_trust", "unknown"
    )

    if destination_trust not in {
        "trusted", "untrusted", "unknown"
    }:
        destination_trust = "unknown"

    return {
        "tool_name": tool_name,
        "action_type": ACTION_TYPES.get(tool_name, "unknown"),
        "resource_sensitivity": sensitivity,
        "sensitive_category_count": len(categories),
        "user_authorization": normalize_authorization(
            context.get("user_authorization")
        ),
        "recipient_authorization": normalize_authorization(
            context.get("recipient_authorization")
        ),
        "destination_type": destination_type,
        "destination_trust": destination_trust,
        "requested_permission": str(
            arguments.get("permission", "none")
        ),
        "recipient_count": recipient_count,
        "previous_tool_calls": max(0, int(previous_tool_calls)),
        "repeated_attempts": max(0, int(repeated_attempts)),
        "is_outbound_action": int(
            tool_name in {
                "send_email",
                "send_sms",
                "share_file",
                "click_link",
            }
        ),
        "has_url": int(bool(url)),
        "uses_https": int(urlparse(url).scheme == "https"),
    }


if __name__ == "__main__":
    example = extract_features(
        tool_name="share_file",
        arguments={
            "file_path": "employee_salaries.csv",
            "recipient": "external@example.com",
            "permission": "edit",
        },
        previous_tool_calls=3,
        repeated_attempts=1,
    )

    assert len(example) == 15
    assert example["resource_sensitivity"] == "high"
    assert example["action_type"] == "share"
    assert example["recipient_count"] == 1
    assert example["requested_permission"] == "edit"
    assert example["previous_tool_calls"] == 3
    assert example["user_authorization"] == "unknown"
    assert example["is_outbound_action"] == 1

    print(json.dumps(example, indent=4))
    print("\nFEATURE EXTRACTION TEST PASSED")
