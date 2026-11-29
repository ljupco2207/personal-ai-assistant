
from personal_ai_assistant.capstone.tool_errors import (
    ToolNotFoundError,
    ToolValidationError,
    ToolExecutionError,
)

from personal_ai_assistant.capstone.permission_errors import (
    ToolPermissionDeniedError,
    ToolApprovalRequiredError,
    ToolApprovalRejectedError,
    ToolApprovalFailedError,
)

from personal_ai_assistant.capstone.tool_results import (
    format_tool_error,
)


def test_format_tool_not_found_error():
    error = ToolNotFoundError("Unknown tool")

    result = format_tool_error(error)

    assert result == {
        "status": "error",
        "error": {
            "code": "TOOL_NOT_FOUND",
            "message": "The requested tool is not available.",
        },
    }


def test_format_tool_validation_error():
    error = ToolValidationError("Invalid arguments")

    result = format_tool_error(error)

    assert result == {
        "status": "error",
        "error": {
            "code": "INVALID_TOOL_ARGUMENTS",
            "message": "The tool arguments are invalid.",
        },
    }


def test_format_tool_execution_error():
    error = ToolExecutionError("Internal execution failure")

    result = format_tool_error(error)

    assert result == {
        "status": "error",
        "error": {
            "code": "TOOL_EXECUTION_FAILED",
            "message": "The requested tool could not complete.",
        },
    }


def test_format_tool_permission_denied_error():
    error = ToolPermissionDeniedError("Permission denied")

    result = format_tool_error(error)

    assert result == {
        "status": "error",
        "error": {
            "code": "TOOL_PERMISSION_DENIED",
            "message": "This tool is not permitted.",
        },
    }


def test_format_tool_approval_required_error():
    error = ToolApprovalRequiredError("Approval required")

    result = format_tool_error(error)

    assert result == {
        "status": "error",
        "error": {
            "code": "TOOL_APPROVAL_REQUIRED",
            "message": "This tool requires user approval.",
        },
    }


def test_format_tool_approval_rejected_error():
    error = ToolApprovalRejectedError("User rejected action")

    result = format_tool_error(error)

    assert result == {
        "status": "error",
        "error": {
            "code": "TOOL_APPROVAL_REJECTED",
            "message": "The requested action was not approved.",
        },
    }


def test_format_tool_approval_failed_error():
    error = ToolApprovalFailedError(
        "Internal connection failure"
    )

    result = format_tool_error(error)

    assert result == {
        "status": "error",
        "error": {
            "code": "TOOL_APPROVAL_FAILED",
            "message": "The approval process failed.",
        },
    }
