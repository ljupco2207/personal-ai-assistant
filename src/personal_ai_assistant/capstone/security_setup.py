
from personal_ai_assistant.capstone.tool_permissions import (
    ToolPermission,
    ToolPermissionPolicy,
)


def build_permission_policy() -> ToolPermissionPolicy:

    return ToolPermissionPolicy({
        "get_current_time": ToolPermission.AUTO,
        "create_reminder": ToolPermission.AUTO,
        "send_email": ToolPermission.APPROVAL,
        "delete_all_files": ToolPermission.DENY,
        "read_file": ToolPermission.AUTO,
        "search_knowledge": ToolPermission.AUTO,
    })
