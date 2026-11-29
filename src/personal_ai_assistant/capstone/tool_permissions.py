
from enum import Enum


class ToolPermission(str, Enum):
    AUTO = "auto"
    APPROVAL = "approval"
    DENY = "deny"


class ToolPermissionPolicy:
    def __init__(
        self,
        permissions: dict[str, ToolPermission],
    ) -> None:
        self._permissions = permissions.copy()

    def get_permission(
        self,
        tool_name: str,
    ) -> ToolPermission:
        """
        Return the permission assigned to a tool.

        Unknown tools are denied by default.
        """
        return self._permissions.get(
            tool_name,
            ToolPermission.DENY,
        )

    def is_allowed(
        self,
        tool_name: str,
    ) -> bool:
        """
        Return True only for tools that can
        execute without additional approval.
        """
        return (
            self.get_permission(tool_name)
            == ToolPermission.AUTO
        )

    def requires_approval(
        self,
        tool_name: str,
    ) -> bool:
        return (
            self.get_permission(tool_name)
            == ToolPermission.APPROVAL
        )
