
from personal_ai_assistant.capstone.tool_errors import (
    ToolError,
    ToolExecutionError,
    ToolTimeoutError,
)

from personal_ai_assistant.capstone.tool_results import (
    format_tool_error,
)


def test_timeout_is_tool_error():

    error = ToolTimeoutError("Timed out")

    assert isinstance(error, ToolError)


def test_timeout_is_execution_error():

    error = ToolTimeoutError("Timed out")

    assert isinstance(error, ToolExecutionError)


def test_timeout_error_code():

    error = ToolTimeoutError("Timed out")

    result = format_tool_error(error)

    assert result["status"] == "error"

    assert result["error"]["code"] == "TOOL_TIMEOUT"


def test_timeout_error_message():

    error = ToolTimeoutError("Timed out")

    result = format_tool_error(error)

    assert result["error"]["message"] == (
        "The requested tool exceeded its execution "
        "time limit. The operation outcome may be uncertain."
    )


def test_timeout_error_does_not_expose_internal_details():

    error = ToolTimeoutError(
        "Internal service at 192.168.1.10 timed out"
    )

    result = format_tool_error(error)

    assert "192.168.1.10" not in (
        result["error"]["message"]
    )


def test_generic_execution_error_remains_unchanged():

    error = ToolExecutionError(
        "Internal execution failure"
    )

    result = format_tool_error(error)

    assert result["error"]["code"] == (
        "TOOL_EXECUTION_FAILED"
    )

    assert result["error"]["message"] == (
        "The requested tool could not complete."
    )
