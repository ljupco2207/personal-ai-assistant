
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import BaseModel, ConfigDict

from personal_ai_assistant.capstone.agent import Agent
from personal_ai_assistant.capstone.tool_registry import (
    Tool,
    ToolRegistry,
)
import json

from personal_ai_assistant.capstone.tool_setup import (
    build_tool_registry,
)
from personal_ai_assistant.capstone.security_setup import (
    build_permission_policy,
)


class ReminderArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task: str


def tool_response(tool_id: str):
    return SimpleNamespace(
        stop_reason="tool_use",
        content=[
            SimpleNamespace(
                type="tool_use",
                id=tool_id,
                name="create_reminder",
                input={"task": "Call John"},
            )
        ],
    )


def final_response():
    return SimpleNamespace(
        stop_reason="end_turn",
        content=[
            SimpleNamespace(
                type="text",
                text="Reminder processed.",
            )
        ],
    )


@pytest.mark.asyncio
async def test_duplicate_tool_is_executed_only_once():
    handler = AsyncMock(
        return_value={"status": "created"}
    )

    registry = ToolRegistry()
    registry.register(
        Tool(
            name="create_reminder",
            description="Create a reminder",
            args_model=ReminderArgs,
            handler=handler,
            deduplicate=True,
        )
    )

    client = MagicMock()
    client.messages.create = AsyncMock(
        side_effect=[
            tool_response("tool_1"),
            tool_response("tool_2"),
            final_response(),
        ]
    )

    agent = Agent(
        client=client,
        registry=registry,
        max_steps=5,
        permission_policy=build_permission_policy()
    )

    result = await agent.run("Remind me to call John")

    assert result == "Reminder processed."
    assert handler.await_count == 1
    assert client.messages.create.await_count == 3


@pytest.mark.asyncio
async def test_agent_recovers_from_invalid_tool_arguments():
    client = MagicMock()

    client.messages.create = AsyncMock(
        side_effect=[
            SimpleNamespace(
                stop_reason="tool_use",
                content=[
                    SimpleNamespace(
                        type="tool_use",
                        id="tool_invalid",
                        name="create_reminder",
                        input={
                            "task": "",
                            "date": "tomorrow",
                        },
                    )
                ],
            ),
            SimpleNamespace(
                stop_reason="tool_use",
                content=[
                    SimpleNamespace(
                        type="tool_use",
                        id="tool_corrected",
                        name="create_reminder",
                        input={
                            "task": "Call John",
                            "date": "tomorrow",
                        },
                    )
                ],
            ),
            SimpleNamespace(
                stop_reason="end_turn",
                content=[
                    SimpleNamespace(
                        type="text",
                        text="Reminder processed.",
                    )
                ],
            ),
        ]
    )

    agent = Agent(
        client=client,
        registry=build_tool_registry(),
        max_steps=5,
        permission_policy=build_permission_policy()
    )

    result = await agent.run(
        "Remind me to call John tomorrow"
    )

    assert result == "Reminder processed."
    assert client.messages.create.await_count == 3

    # The second request to Claude should contain
    # the validation error from the first tool call.
    second_call = client.messages.create.await_args_list[1]
    messages = second_call.kwargs["messages"]

    error_result = messages[2]["content"][0]

    assert error_result["is_error"] is True

    error_data = json.loads(error_result["content"])

    assert error_data["status"] == "error"
    assert (
        error_data["error"]["code"]
        == "INVALID_TOOL_ARGUMENTS"
    )

