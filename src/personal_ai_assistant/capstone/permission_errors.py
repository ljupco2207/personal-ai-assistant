from personal_ai_assistant.capstone.tool_errors import (
    ToolError,
)


class ToolPermissionDeniedError(ToolError):
    pass


class ToolApprovalRequiredError(ToolError):
    pass


class ToolApprovalRejectedError(ToolError):
    pass


class ToolApprovalFailedError(ToolError):
    pass

class ToolApprovalTimeoutError(ToolError):
    pass