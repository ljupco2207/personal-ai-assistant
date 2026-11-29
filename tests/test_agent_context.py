
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from personal_ai_assistant.capstone.agent import Agent
from personal_ai_assistant.capstone.context_manager import (
    ContextManager,
)
from personal_ai_assistant.capstone.conversation_manager import (
    ConversationManager,
)
from personal_ai_assistant.capstone.security_setup import (
    build_permission_policy,
)
from personal_ai_assistant.capstone.tool_setup import (
    build_tool_registry,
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
async def test_agent_trims_context_but_preserves_full_history():
    captured_messages = []

    responses = iter([
        text_response("Answer 1"),
        text_response("Answer 2"),
        text_response("Answer 3"),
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
        context_manager=ContextManager(max_turns=1),
        permission_policy=build_permission_policy(),
    )

    conversation = ConversationManager().create()

    await agent.run("Question 1", conversation)
    await agent.run("Question 2", conversation)
    await agent.run("Question 3", conversation)

    # All three turns remain in stored history.
    assert len(conversation.messages) == 6

    # First API request: only Question 1.
    assert len(captured_messages[0]) == 1

    # Second request: Turn 1 + Question 2.
    assert len(captured_messages[1]) == 3

    # Third request: Turn 2 + Question 3.
    assert len(captured_messages[2]) == 3

    assert captured_messages[2][0]["content"] == "Question 2"
    assert captured_messages[2][2]["content"] == "Question 3"

    assert all(
        message.get("content") != "Question 1"
        for message in captured_messages[2]
    )
