
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from personal_ai_assistant.capstone.agent import (
    Agent,
    AgentMaxStepsError,
)
from personal_ai_assistant.capstone.tool_setup import (
    build_tool_registry,
)
from personal_ai_assistant.capstone.security_setup import (
    build_permission_policy,
)


def make_text_response(text: str):
    return SimpleNamespace(
        stop_reason="end_turn",
        content=[
            SimpleNamespace(
                type="text",
                text=text,
            )
        ],
    )


def make_tool_response(
    tool_id: str,
    name: str,
    arguments: dict,
):
    return SimpleNamespace(
        stop_reason="tool_use",
        content=[
            SimpleNamespace(
                type="tool_use",
                id=tool_id,
                name=name,
                input=arguments,
            )
        ],
    )


def make_agent(responses, max_steps=5):
    captured_messages = []
    response_iterator = iter(responses)

    async def mock_create(**kwargs):
        captured_messages.append(
            deepcopy(kwargs["messages"])
        )
        return next(response_iterator)

    client = MagicMock()
    client.messages.create = AsyncMock(
        side_effect=mock_create
    )

    agent = Agent(
        client=client,
        registry=build_tool_registry(),
        max_steps=max_steps,
        permission_policy=build_permission_policy(),
    )

    return agent, client, captured_messages


@pytest.mark.asyncio
async def test_agent_returns_direct_response():
    agent, client, _ = make_agent([
        make_text_response("Hello!")
    ])

    result = await agent.run("Hi")

    assert result == "Hello!"
    assert client.messages.create.await_count == 1


@pytest.mark.asyncio
async def test_agent_executes_tool_then_returns_answer():
    agent, client, captured_messages = make_agent([
        make_tool_response(
            "tool_1",
            "get_current_time",
            {},
        ),
        make_text_response("The time is available."),
    ])

    result = await agent.run("What time is it?")

    assert result == "The time is available."
    assert client.messages.create.await_count == 2

    messages = captured_messages[1]

    assert len(messages) == 3
    assert messages[1]["role"] == "assistant"
    assert messages[2]["role"] == "user"
    assert messages[2]["content"][0]["tool_use_id"] == "tool_1"


@pytest.mark.asyncio
async def test_agent_supports_multiple_tool_rounds():
    agent, client, captured_messages = make_agent([
        make_tool_response(
            "tool_1",
            "get_current_time",
            {},
        ),
        make_tool_response(
            "tool_2",
            "create_reminder",
            {
                "task": "Call John",
                "date": "tomorrow at 10 AM",
            },
        ),
        make_text_response("Reminder processed."),
    ])

    result = await agent.run(
        "Remind me to call John tomorrow"
    )

    assert result == "Reminder processed."
    assert client.messages.create.await_count == 3

    messages = captured_messages[2]

    assert len(messages) == 5
    assert messages[4]["content"][0]["tool_use_id"] == "tool_2"


@pytest.mark.asyncio
async def test_agent_stops_at_max_steps():
    agent, client, _ = make_agent(
        [
            make_tool_response(
                "tool_1",
                "get_current_time",
                {},
            ),
            make_tool_response(
                "tool_2",
                "get_current_time",
                {},
            ),
        ],
        max_steps=2,
    )

    with pytest.raises(AgentMaxStepsError):
        await agent.run("Keep checking the time")

    assert client.messages.create.await_count == 2
