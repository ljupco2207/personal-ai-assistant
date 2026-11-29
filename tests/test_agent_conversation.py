
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from personal_ai_assistant.capstone.agent import Agent
from personal_ai_assistant.capstone.conversation_manager import (
    ConversationManager,
)
from personal_ai_assistant.capstone.tool_setup import (
    build_tool_registry,
)
from personal_ai_assistant.capstone.security_setup import (
    build_permission_policy,
)


def text_response(text: str):
    return SimpleNamespace(
        stop_reason="end_turn",
        content=[
            SimpleNamespace(
                type="text",
                text=text,
            )
        ],
    )


@pytest.mark.asyncio
async def test_agent_remembers_previous_turn():
    client = MagicMock()
    client.messages.create = AsyncMock(
        side_effect=[
            text_response("Nice to meet you, Alex."),
            text_response("Your name is Alex."),
        ]
    )

    agent = Agent(
        client=client,
        registry=build_tool_registry(),
        permission_policy=build_permission_policy()
    )

    manager = ConversationManager()
    conversation = manager.create()

    await agent.run("My name is Alex", conversation)
    await agent.run("What is my name?", conversation)

    assert len(conversation.messages) == 4

    second_call = client.messages.create.await_args_list[1]
    messages = second_call.kwargs["messages"]

    assert messages[0]["content"] == "My name is Alex"
    assert messages[2]["content"] == "What is my name?"



@pytest.mark.asyncio
async def test_conversations_are_isolated():
    captured_messages = []

    responses = iter([
        text_response("Hello Alex."),
        text_response("Hello Sarah."),
    ])

    async def mock_create(**kwargs):
        captured_messages.append(
            deepcopy(kwargs["messages"])
        )
        return next(responses)

    client = MagicMock()
    client.messages.create = AsyncMock(
        side_effect=mock_create
    )

    agent = Agent(
        client=client,
        registry=build_tool_registry(),
        permission_policy=build_permission_policy()
    )

    manager = ConversationManager()

    conversation_a = manager.create()
    conversation_b = manager.create()

    await agent.run("My name is Alex", conversation_a)
    await agent.run("My name is Sarah", conversation_b)

    assert len(conversation_a.messages) == 2
    assert len(conversation_b.messages) == 2

    assert len(captured_messages) == 2

    # Capture of the first API request
    assert captured_messages[0] == [
        {
            "role": "user",
            "content": "My name is Alex",
        }
    ]

    # Capture of the second API request
    assert captured_messages[1] == [
        {
            "role": "user",
            "content": "My name is Sarah",
        }
    ]


@pytest.mark.asyncio
async def test_failed_turn_does_not_commit_history():
    client = MagicMock()
    client.messages.create = AsyncMock(
        side_effect=RuntimeError("API unavailable")
    )

    agent = Agent(
        client=client,
        registry=build_tool_registry(),
        permission_policy=build_permission_policy()
    )

    manager = ConversationManager()
    conversation = manager.create()

    original_messages = deepcopy(conversation.messages)

    with pytest.raises(RuntimeError):
        await agent.run("Hello", conversation)

    assert conversation.messages == original_messages
