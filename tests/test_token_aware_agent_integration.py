
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from personal_ai_assistant.capstone.agent import Agent
from personal_ai_assistant.capstone.conversation import (
    Conversation,
)
from personal_ai_assistant.capstone.context_manager import (
    ContextManager,
)
from personal_ai_assistant.memory.context_budget import (
    ContextBudget,
)
from personal_ai_assistant.memory.estimated_token_counter import (
    EstimatedTokenCounter,
)
from personal_ai_assistant.memory.token_aware_context_manager import (
    ContextBudgetExceededError,
    TokenAwareContextManager,
)


def make_manager(
    context_window: int = 4_000,
    reserved_output_tokens: int = 200,
    safety_margin: int = 100,
) -> TokenAwareContextManager:

    return TokenAwareContextManager(
        token_counter=EstimatedTokenCounter(),
        budget=ContextBudget(
            context_window=context_window,
            reserved_output_tokens=reserved_output_tokens,
            safety_margin=safety_margin,
        ),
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


def make_history(
    turns: int = 3,
    size: int = 100,
) -> list[dict]:

    messages = []

    for index in range(turns):
        messages.extend([
            {
                "role": "user",
                "content": (
                    f"Question {index}: " + "x" * size
                ),
            },
            {
                "role": "assistant",
                "content": (
                    f"Answer {index}: " + "y" * size
                ),
            },
        ])

    return messages


@pytest.fixture
def client():
    client = MagicMock()
    client.messages.create = AsyncMock(
        return_value=make_text_response("Final answer")
    )
    return client


@pytest.fixture
def registry():
    registry = MagicMock()
    registry.get_definitions.return_value = []
    return registry


def make_agent(client, registry, manager=None):
    return Agent(
        client=client,
        registry=registry,
        token_aware_context_manager=(
            manager if manager is not None
            else make_manager()
        ),
        max_output_tokens=200,
    )


class TestAgentConfiguration:

    def test_accepts_token_aware_manager(
        self, client, registry
    ):
        manager = make_manager()

        agent = make_agent(
            client, registry, manager
        )

        assert agent.token_aware_context_manager is manager

    def test_rejects_two_context_managers(
        self, client, registry
    ):
        with pytest.raises(ValueError):
            Agent(
                client=client,
                registry=registry,
                context_manager=ContextManager(),
                token_aware_context_manager=make_manager(),
                max_output_tokens=200,
            )

    def test_rejects_output_above_reservation(
        self, client, registry
    ):
        with pytest.raises(ValueError):
            Agent(
                client=client,
                registry=registry,
                token_aware_context_manager=make_manager(),
                max_output_tokens=201,
            )

    @pytest.mark.parametrize(
        "value",
        [0, -1, True, 1.5],
    )
    def test_rejects_invalid_output_limit(
        self, client, registry, value
    ):
        with pytest.raises(ValueError):
            Agent(
                client=client,
                registry=registry,
                max_output_tokens=value,
            )


class TestTokenAwareAgent:

    @pytest.mark.asyncio
    async def test_small_history_preserved(
        self, client, registry
    ):
        agent = make_agent(client, registry)

        history = make_history(turns=2)

        conversation = Conversation(
            messages=deepcopy(history)
        )

        answer = await agent.run(
            "Current question",
            conversation,
        )

        request = (
            client.messages.create.call_args.kwargs
        )

        assert answer == "Final answer"

        assert request["messages"] == history + [
            {
                "role": "user",
                "content": "Current question",
            }
        ]

    @pytest.mark.asyncio
    async def test_large_history_trimmed(
        self, client, registry
    ):
        agent = make_agent(client, registry)

        history = make_history(
            turns=10,
            size=2_000,
        )

        conversation = Conversation(
            messages=deepcopy(history)
        )

        await agent.run(
            "Current question",
            conversation,
        )

        messages = (
            client.messages.create.call_args.kwargs[
                "messages"
            ]
        )

        assert len(messages) < len(history) + 1
        assert messages[0]["role"] == "user"
        assert messages[-1]["content"] == (
            "Current question"
        )

    @pytest.mark.asyncio
    async def test_trimming_does_not_delete_history(
        self, client, registry
    ):
        agent = make_agent(client, registry)

        history = make_history(
            turns=10,
            size=2_000,
        )

        conversation = Conversation(
            messages=deepcopy(history)
        )

        await agent.run(
            "Current question",
            conversation,
        )

        assert conversation.messages[:len(history)] == history

        assert len(conversation.messages) == (
            len(history) + 2
        )

    @pytest.mark.asyncio
    async def test_output_limit_forwarded(
        self, client, registry
    ):
        agent = make_agent(client, registry)

        await agent.run("Hello")

        request = (
            client.messages.create.call_args.kwargs
        )

        assert request["max_tokens"] == 200

    @pytest.mark.asyncio
    async def test_oversized_user_request(
        self, client, registry
    ):
        agent = make_agent(client, registry)

        conversation = Conversation(
            messages=make_history()
        )

        original = deepcopy(conversation.messages)

        with pytest.raises(ContextBudgetExceededError):
            await agent.run(
                "x" * 100_000,
                conversation,
            )

        client.messages.create.assert_not_awaited()

        assert conversation.messages == original


from anthropic.types import ToolUseBlock, TextBlock


class TestTokenAwareToolExecution:

    @staticmethod
    def tool_response():
        return SimpleNamespace(
            stop_reason="tool_use",
            content=[
                ToolUseBlock(
                    type="tool_use",
                    id="tool_123",
                    name="get_current_time",
                    input={},
                )
            ],
        )

    @staticmethod
    def tool_result(size: int):
        return [
            {
                "type": "tool_result",
                "tool_use_id": "tool_123",
                "content": "x" * size,
            }
        ]

    @pytest.mark.asyncio
    async def test_context_recalculated_after_tool(
        self, client, registry
    ):
        agent = make_agent(client, registry)

        history = make_history(
            turns=3,
            size=1_000,
        )

        conversation = Conversation(
            messages=deepcopy(history)
        )

        client.messages.create.side_effect = [
            self.tool_response(),
            make_text_response("Final answer"),
        ]

        agent._execute_tool_blocks = AsyncMock(
            return_value=self.tool_result(5_000)
        )

        await agent.run(
            "What time is it?",
            conversation,
        )

        calls = (
            client.messages.create.call_args_list
        )

        first_messages = calls[0].kwargs["messages"]
        second_messages = calls[1].kwargs["messages"]

        first_history = first_messages[:-1]
        second_history = second_messages[:-3]

        assert len(second_history) < len(first_history)

        assert client.messages.create.await_count == 2

    @pytest.mark.asyncio
    async def test_current_tool_pair_preserved(
        self, client, registry
    ):
        agent = make_agent(client, registry)

        client.messages.create.side_effect = [
            self.tool_response(),
            make_text_response("Final answer"),
        ]

        tool_results = self.tool_result(500)

        agent._execute_tool_blocks = AsyncMock(
            return_value=tool_results
        )

        await agent.run("What time is it?")

        messages = (
            client.messages.create.call_args_list[1]
            .kwargs["messages"]
        )

        assert messages[-3]["role"] == "user"
        assert messages[-2]["role"] == "assistant"
        assert messages[-1]["role"] == "user"

        tool_use = messages[-2]["content"][0]
        tool_result = messages[-1]["content"][0]

        assert tool_use.id == tool_result["tool_use_id"]

    @pytest.mark.asyncio
    async def test_complete_tool_turn_saved(
        self, client, registry
    ):
        agent = make_agent(client, registry)

        history = make_history(
            turns=5,
            size=2_000,
        )

        conversation = Conversation(
            messages=deepcopy(history)
        )

        client.messages.create.side_effect = [
            self.tool_response(),
            make_text_response("Final answer"),
        ]

        agent._execute_tool_blocks = AsyncMock(
            return_value=self.tool_result(500)
        )

        await agent.run(
            "What time is it?",
            conversation,
        )

        assert conversation.messages[:len(history)] == history

        assert len(conversation.messages) == (
            len(history) + 4
        )

        new_turn = conversation.messages[-4:]

        assert [message["role"] for message in new_turn] == [
            "user",
            "assistant",
            "user",
            "assistant",
        ]

    @pytest.mark.asyncio
    async def test_oversized_tool_result_stops_run(
        self, client, registry
    ):
        agent = make_agent(client, registry)

        client.messages.create.return_value = (
            self.tool_response()
        )

        agent._execute_tool_blocks = AsyncMock(
            return_value=self.tool_result(100_000)
        )

        conversation = Conversation(
            messages=make_history()
        )

        original = deepcopy(conversation.messages)

        with pytest.raises(ContextBudgetExceededError):
            await agent.run(
                "Execute tool",
                conversation,
            )

        assert client.messages.create.await_count == 1

        agent._execute_tool_blocks.assert_awaited_once()

        assert conversation.messages == original

    @pytest.mark.asyncio
    async def test_previous_sdk_blocks_supported(
        self, client, registry
    ):
        agent = make_agent(client, registry)

        conversation = Conversation(
            messages=[
                {
                    "role": "user",
                    "content": "My codename is Orion",
                },
                {
                    "role": "assistant",
                    "content": [
                        TextBlock(
                            type="text",
                            text="Understood",
                        )
                    ],
                },
            ]
        )

        await agent.run(
            "What is my codename?",
            conversation,
        )

        messages = (
            client.messages.create.call_args.kwargs[
                "messages"
            ]
        )

        assert len(messages) == 3
        assert messages[1]["content"][0].text == (
            "Understood"
        )
