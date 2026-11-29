import pytest

from personal_ai_assistant.capstone.tool_errors import (
    ToolExecutionError,
    ToolNotFoundError,
    ToolValidationError,
)
from personal_ai_assistant.capstone.tool_registry import (
    Tool,
    ToolRegistry,
)
from personal_ai_assistant.capstone.tool_setup import (
    build_tool_registry,
)
from personal_ai_assistant.capstone.time_tool import (
    GetCurrentTimeArgs,
)


@pytest.mark.asyncio
async def test_unknown_tool_raises_not_found():
    registry = build_tool_registry()

    with pytest.raises(ToolNotFoundError):
        await registry.execute(
            "delete_everything",
            {},
        )


@pytest.mark.asyncio
async def test_invalid_arguments_raise_validation_error():
    registry = build_tool_registry()

    with pytest.raises(ToolValidationError):
        await registry.execute(
            "create_reminder",
            {
                "task": "",
                "date": "tomorrow",
            },
        )


@pytest.mark.asyncio
async def test_extra_arguments_are_rejected():
    registry = build_tool_registry()

    with pytest.raises(ToolValidationError):
        await registry.execute(
            "get_current_time",
            {
                "unexpected": "value",
            },
        )


@pytest.mark.asyncio
async def test_handler_failure_raises_execution_error():

    async def failing_handler(args):
        raise RuntimeError("Database unavailable")

    registry = ToolRegistry()

    registry.register(
        Tool(
            name="failing_tool",
            description="A tool that always fails",
            args_model=GetCurrentTimeArgs,
            handler=failing_handler,
        )
    )

    with pytest.raises(ToolExecutionError):
        await registry.execute(
            "failing_tool",
            {},
        )