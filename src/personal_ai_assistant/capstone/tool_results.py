from typing import Any

from personal_ai_assistant.capstone.tool_errors import (
    ToolError,
    ToolNotFoundError,
    ToolValidationError,
    ToolTimeoutError,
)

from personal_ai_assistant.capstone.permission_errors import (
    ToolPermissionDeniedError,
    ToolApprovalRequiredError,
    ToolApprovalRejectedError,
    ToolApprovalFailedError,
    ToolApprovalTimeoutError
)


def format_tool_error(
    error: ToolError,
) -> dict[str, Any]:

    if isinstance(error, ToolPermissionDeniedError):
        code = "TOOL_PERMISSION_DENIED"
        message = "This tool is not permitted."

    elif isinstance(error, ToolApprovalRequiredError):
        code = "TOOL_APPROVAL_REQUIRED"
        message = "This tool requires user approval."

    elif isinstance(error, ToolApprovalRejectedError):
        code = "TOOL_APPROVAL_REJECTED"
        message = "The requested action was not approved."

    elif isinstance(error, ToolApprovalFailedError):
        code = "TOOL_APPROVAL_FAILED"
        message = "The approval process failed."

    elif isinstance(error, ToolNotFoundError):
        code = "TOOL_NOT_FOUND"
        message = "The requested tool is not available."

    elif isinstance(error, ToolValidationError):
        code = "INVALID_TOOL_ARGUMENTS"
        message = "The tool arguments are invalid."
    elif isinstance(error, ToolTimeoutError):
        code = "TOOL_TIMEOUT"
        message = (
            "The requested tool exceeded its execution "
            "time limit. The operation outcome may be uncertain."
        )
    elif isinstance(error, ToolApprovalTimeoutError):
        code = "TOOL_APPROVAL_TIMEOUT"
        message = (
            "The approval request expired. "
            "The requested tool was not executed."
        )

    else:
        code = "TOOL_EXECUTION_FAILED"
        message = "The requested tool could not complete."

    return {
        "status": "error",
        "error": {
            "code": code,
            "message": message,
        },
    }
