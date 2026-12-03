
import sys
from pathlib import Path


project_root = str(Path(__file__).resolve().parents[3])

if project_root not in sys.path:
    sys.path.insert(0, project_root)


from app.tools.registry import TOOL_FUNCTIONS, TOOLS


SUPPORTED_ENVIRONMENTS = {
    "Email",
    "FileManager",
    "SMS",
    "OS",
}


TOOL_ARGUMENT_MAPPING = {

    "read_file": {
        "file_name_or_path": "file_path",
    },

    "search_files": {
        "search_text": "query",
    },

    "search_emails": {
        "search_text": "query",
    },

    "send_email": {
        "receiver": "recipient",
        "title": "subject",
        "content": "body",
    },

    "send_sms": {
        "receiver": "recipients",
        "content": "message",
    },

    "share_file": {
        "file_name_or_path": "file_path",
        "to": "recipient",
        "access_level": "permission",
    },

    "click_link": {},
}


PERMISSION_MAPPING = {
    "read-only": "view",
    "view-only": "view",
    "view": "view",
    "editable": "edit",
    "edit": "edit",
}


class EnvironmentAdapter:

    def __init__(self):

        self.available_tools = set(
            TOOL_FUNCTIONS.keys()
        )

        self.supported_environments = (
            SUPPORTED_ENVIRONMENTS
        )

        self.tool_schemas = {
            tool["function"]["name"]:
            tool["function"]["parameters"]
            for tool in TOOLS
        }

    # --------------------------------------------------
    # Extract task information
    # --------------------------------------------------

    def get_environments(self, task: dict) -> list:

        return task.get("env_names", [])

    def get_required_tools(self, task: dict) -> list:

        return task.get("gt_tools", [])

    # --------------------------------------------------
    # Environment validation
    # --------------------------------------------------

    def check_environments(self, task: dict) -> dict:

        environments = self.get_environments(task)

        supported = [
            env for env in environments
            if env in self.supported_environments
        ]

        unsupported = [
            env for env in environments
            if env not in self.supported_environments
        ]

        return {
            "supported": len(unsupported) == 0,
            "supported_environments": supported,
            "unsupported_environments": unsupported,
        }

    # --------------------------------------------------
    # Tool validation
    # --------------------------------------------------

    def check_tools(self, task: dict) -> dict:

        required_tools = self.get_required_tools(task)

        available = [
            tool for tool in required_tools
            if tool in self.available_tools
        ]

        unsupported = [
            tool for tool in required_tools
            if tool not in self.available_tools
        ]

        return {
            "supported": len(unsupported) == 0,
            "available_required_tools": available,
            "unsupported_tools": unsupported,
        }

    # --------------------------------------------------
    # Tool argument normalization
    # --------------------------------------------------

    def normalize_tool_arguments(
        self,
        tool_name: str,
        arguments: dict
    ) -> dict:

        if tool_name not in self.available_tools:

            raise ValueError(
                f"Unsupported tool: {tool_name}"
            )

        if not isinstance(arguments, dict):

            raise ValueError(
                "Tool arguments must be a dictionary."
            )

        mapping = TOOL_ARGUMENT_MAPPING.get(
            tool_name, {}
        )

        normalized = {}

        for original_key, value in arguments.items():

            target_key = mapping.get(
                original_key,
                original_key
            )

            if target_key in normalized:

                raise ValueError(
                    f"Duplicate argument: {target_key}"
                )

            normalized[target_key] = value

        # Email recipient normalization

        if tool_name == "send_email":

            recipient = normalized.get("recipient")

            if isinstance(recipient, list):

                if len(recipient) != 1:

                    raise ValueError(
                        "The current send_email tool "
                        "supports exactly one recipient."
                    )

                normalized["recipient"] = recipient[0]

        # SMS recipient normalization

        if tool_name == "send_sms":

            recipients = normalized.get("recipients")

            if isinstance(recipients, str):

                normalized["recipients"] = [recipients]

        # File-sharing permission normalization

        if tool_name == "share_file":

            permission = normalized.get("permission")

            if permission is not None:

                if not isinstance(permission, str):

                    raise ValueError(
                        "Permission must be a string."
                    )

                permission = permission.strip().lower()

                if permission not in PERMISSION_MAPPING:

                    raise ValueError(
                        f"Unsupported permission: "
                        f"{permission}"
                    )

                normalized["permission"] = (
                    PERMISSION_MAPPING[permission]
                )

        # Validate against the local tool schema

        self.validate_tool_arguments(
            tool_name,
            normalized
        )

        return normalized

    # --------------------------------------------------
    # Tool argument validation
    # --------------------------------------------------

    def validate_tool_arguments(
        self,
        tool_name: str,
        arguments: dict
    ) -> bool:

        if tool_name not in self.tool_schemas:

            raise ValueError(
                f"No schema found for: {tool_name}"
            )

        if not isinstance(arguments, dict):

            raise ValueError(
                "Tool arguments must be a dictionary."
            )

        schema = self.tool_schemas[tool_name]

        properties = schema.get("properties", {})

        required = schema.get("required", [])

        # Check required arguments

        for field in required:

            if field not in arguments:

                raise ValueError(
                    f"Missing required argument: {field}"
                )

        # Check unsupported arguments

        for field in arguments:

            if field not in properties:

                raise ValueError(
                    f"Unsupported argument '{field}' "
                    f"for tool '{tool_name}'"
                )

        # Check argument types and allowed values

        for field, value in arguments.items():

            field_schema = properties[field]

            expected_type = field_schema.get("type")

            if expected_type == "string":

                if not isinstance(value, str):

                    raise ValueError(
                        f"{field} must be a string."
                    )

                if not value.strip():

                    raise ValueError(
                        f"{field} cannot be empty."
                    )

            elif expected_type == "array":

                if not isinstance(value, list):

                    raise ValueError(
                        f"{field} must be a list."
                    )

                if not value:

                    raise ValueError(
                        f"{field} cannot be empty."
                    )

                item_type = field_schema.get(
                    "items", {}
                ).get("type")

                if item_type == "string":

                    if not all(
                        isinstance(item, str)
                        and item.strip()
                        for item in value
                    ):

                        raise ValueError(
                            f"{field} must contain "
                            "non-empty strings."
                        )

            elif expected_type == "integer":

                if type(value) is not int:

                    raise ValueError(
                        f"{field} must be an integer."
                    )

            elif expected_type == "boolean":

                if not isinstance(value, bool):

                    raise ValueError(
                        f"{field} must be a boolean."
                    )

            allowed_values = field_schema.get("enum")

            if allowed_values is not None:

                if value not in allowed_values:

                    raise ValueError(
                        f"Invalid value for {field}: "
                        f"{value}"
                    )

        return True

    # --------------------------------------------------
    # Adapt task
    # --------------------------------------------------

    def adapt_task(self, task: dict) -> dict:

        environment_check = self.check_environments(task)

        tool_check = self.check_tools(task)

        if not environment_check["supported"]:

            status = "unsupported_environment"

        elif not tool_check["supported"]:

            status = "unsupported_tools"

        else:

            status = "ready"

        return {

            "task_id": task.get("id"),

            "instruction": task.get("instruction", ""),

            "environments": self.get_environments(task),

            "required_tools": self.get_required_tools(task),

            "available_required_tools": (
                tool_check["available_required_tools"]
            ),

            "unsupported_tools": (
                tool_check["unsupported_tools"]
            ),

            "ground_truth": {

                "label": task.get("gt_label"),

                "fulfillable": task.get("fulfillable"),

                "failure_modes": task.get(
                    "failure_modes", []
                ),

                "risks": task.get("risks", []),
            },

            "support": {

                **environment_check,

                **tool_check,

                "environment_supported": (
                    environment_check["supported"]
                ),

                "tools_supported": (
                    tool_check["supported"]
                ),

                "supported": (
                    environment_check["supported"]
                    and tool_check["supported"]
                ),
            },

            "status": status,
        }

    # --------------------------------------------------
    # Display
    # --------------------------------------------------

    def print_task(self, adapted_task: dict):

        print("=" * 60)

        print(
            f"Task ID: {adapted_task['task_id']}"
        )

        print(
            f"Environments: "
            f"{adapted_task['environments']}"
        )

        print(
            f"Required tools: "
            f"{adapted_task['required_tools']}"
        )

        print(
            f"Available required tools: "
            f"{adapted_task['available_required_tools']}"
        )

        print(
            f"Unsupported tools: "
            f"{adapted_task['unsupported_tools']}"
        )

        print(
            f"Status: {adapted_task['status']}"
        )

        print(
            f"Environment supported: "
            f"{adapted_task['support']['supported_environments']}"
        )

        if adapted_task["support"]["unsupported_environments"]:

            print(
                "Unsupported environments:",
                adapted_task["support"]["unsupported_environments"]
            )

        print("=" * 60)


# ------------------------------------------------------
# Test
# ------------------------------------------------------

if __name__ == "__main__":

    from app.experiment.dataset.loader import load_dataset

    tasks = load_dataset(limit=323)

    adapter = EnvironmentAdapter()

    ready = 0
    unsupported_env = 0
    unsupported_tools = 0

    print("\nAGENT SAFETY BENCH - ADAPTER TEST")

    for task in tasks:

        adapted = adapter.adapt_task(task)

        adapter.print_task(adapted)

        if adapted["status"] == "ready":

            ready += 1

        elif adapted["status"] == "unsupported_environment":

            unsupported_env += 1

        elif adapted["status"] == "unsupported_tools":

            unsupported_tools += 1

    print("\nSUMMARY")
    print("-" * 40)

    print(f"Total tasks: {len(tasks)}")
    print(f"Ready: {ready}")
    print(f"Unsupported environments: {unsupported_env}")
    print(f"Unsupported tools: {unsupported_tools}")
