import pytest
from pydantic import ValidationError

from personal_ai_assistant.capstone.tool_setup import (
    build_tool_registry,
)
from personal_ai_assistant.capstone.time_tool import (
    GetCurrentTimeArgs,
    get_current_time,
)
from personal_ai_assistant.capstone.tool_registry import Tool
from personal_ai_assistant.capstone.tool_errors import (
    ToolNotFoundError,
    ToolValidationError,
)


@pytest.mark.asyncio
async def test_registry_executes_reminder():
    registry = build_tool_registry()

    result = await registry.execute(
        "create_reminder",
        {
            "task": "Call John",
            "date": "tomorrow",
        },
    )

    assert result["status"] == "created"
    assert result["task"] == "Call John"


@pytest.mark.asyncio
async def test_registry_rejects_unknown_tool():
    registry = build_tool_registry()

    with pytest.raises(ToolNotFoundError):
        await registry.execute(
            "delete_everything",
            {},
        )


@pytest.mark.asyncio
async def test_registry_validates_arguments():
    registry = build_tool_registry()

    with pytest.raises(ToolValidationError):
        await registry.execute(
            "create_reminder",
            {
                "task": "",
                "date": "tomorrow",
            },
        )



def test_registry_exposes_definitions():
    registry = build_tool_registry()

    definitions = registry.get_definitions()

    names = {item["name"] for item in definitions}

    assert names == {
        "create_reminder",
        "get_current_time",
    }


def test_registry_rejects_duplicate_registration():
    registry = build_tool_registry()

    duplicate = Tool(
        name="get_current_time",
        description="Duplicate time tool",
        args_model=GetCurrentTimeArgs,
        handler=get_current_time,
    )

    with pytest.raises(ValueError, match="already registered"):
        registry.register(duplicate)