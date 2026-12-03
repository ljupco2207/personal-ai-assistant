
import json

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from anthropic.types import TextBlock, ToolUseBlock

from personal_ai_assistant.memory.estimated_token_counter import (
    EstimatedTokenCounter,
)
from personal_ai_assistant.memory.llm_conversation_summarizer import (
    LLMConversationSummarizer,
    SummarizationError,
)


def make_response(
    text="User prefers Swift.",
    stop_reason="end_turn",
):
    return SimpleNamespace(
        stop_reason=stop_reason,
        content=[
            TextBlock(
                type="text",
                text=text,
            )
        ],
    )


@pytest.fixture
def client():
    client = MagicMock()

    client.messages.create = AsyncMock(
        return_value=make_response()
    )

    return client


@pytest.fixture
def summarizer(client):
    return LLMConversationSummarizer(
        client=client,
        token_counter=EstimatedTokenCounter(),
    )


@pytest.fixture
def messages():
    return [
        {
            "role": "user",
            "content": "My favorite language is Swift.",
        },
        {
            "role": "assistant",
            "content": "Understood.",
        },
    ]


class TestLLMConversationSummarizer:

    @pytest.mark.asyncio
    async def test_initial_summary(
        self, summarizer, messages
    ):
        result = await summarizer.summarize(messages)

        assert result == "User prefers Swift."

    @pytest.mark.asyncio
    async def test_incremental_summary(
        self, summarizer, client, messages
    ):
        await summarizer.summarize(
            messages,
            previous_summary="Project codename is Orion.",
        )

        request = client.messages.create.call_args.kwargs

        payload = json.loads(
            request["messages"][0]["content"]
        )

        assert payload["previous_summary"] == (
            "Project codename is Orion."
        )

        assert payload["new_messages"] == messages

    @pytest.mark.asyncio
    async def test_initial_summary_payload(
        self, summarizer, client, messages
    ):
        await summarizer.summarize(messages)

        request = client.messages.create.call_args.kwargs

        payload = json.loads(
            request["messages"][0]["content"]
        )

        assert payload["previous_summary"] is None
        assert payload["new_messages"] == messages

    @pytest.mark.asyncio
    async def test_empty_messages_rejected(
        self, summarizer, client
    ):
        with pytest.raises(ValueError):
            await summarizer.summarize([])

        client.messages.create.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("text", ["", "   ", "\n"])
    async def test_empty_summary_rejected(
        self, summarizer, client, messages, text
    ):
        client.messages.create.return_value = (
            make_response(text=text)
        )

        with pytest.raises(SummarizationError):
            await summarizer.summarize(messages)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "stop_reason",
        ["max_tokens", "tool_use", "stop_sequence"],
    )
    async def test_incomplete_summary_rejected(
        self,
        summarizer,
        client,
        messages,
        stop_reason,
    ):
        client.messages.create.return_value = (
            make_response(stop_reason=stop_reason)
        )

        with pytest.raises(SummarizationError):
            await summarizer.summarize(messages)

    @pytest.mark.asyncio
    async def test_summary_token_limit(
        self, summarizer, client, messages
    ):
        client.messages.create.return_value = (
            make_response(text="x" * 10_000)
        )

        with pytest.raises(SummarizationError):
            await summarizer.summarize(messages)

    @pytest.mark.asyncio
    async def test_input_token_limit(
        self, summarizer, client
    ):
        messages = [
            {
                "role": "user",
                "content": "x" * 100_000,
            }
        ]

        with pytest.raises(SummarizationError):
            await summarizer.summarize(messages)

        client.messages.create.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_api_failure_propagated(
        self, summarizer, client, messages
    ):
        client.messages.create.side_effect = (
            RuntimeError("API unavailable")
        )

        with pytest.raises(
            RuntimeError,
            match="API unavailable",
        ):
            await summarizer.summarize(messages)

    @pytest.mark.asyncio
    async def test_output_configuration(
        self, summarizer, client, messages
    ):
        await summarizer.summarize(messages)

        request = client.messages.create.call_args.kwargs

        assert request["model"] == "claude-haiku-4-5"
        assert request["max_tokens"] == 1_024

    @pytest.mark.asyncio
    async def test_no_tools_available(
        self, summarizer, client, messages
    ):
        await summarizer.summarize(messages)

        request = client.messages.create.call_args.kwargs

        assert "tools" not in request
        assert "tool_choice" not in request

    @pytest.mark.asyncio
    async def test_sdk_content_blocks_serialized(
        self, summarizer, client
    ):
        messages = [
            {
                "role": "user",
                "content": "What time is it?",
            },
            {
                "role": "assistant",
                "content": [
                    ToolUseBlock(
                        type="tool_use",
                        id="tool_123",
                        name="get_current_time",
                        input={},
                    )
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "tool_123",
                        "content": "11:18 AM",
                    }
                ],
            },
            {
                "role": "assistant",
                "content": [
                    TextBlock(
                        type="text",
                        text="It is 11:18 AM.",
                    )
                ],
            },
        ]

        await summarizer.summarize(messages)

        request = client.messages.create.call_args.kwargs

        payload = json.loads(
            request["messages"][0]["content"]
        )

        serialized_messages = payload["new_messages"]

        assert serialized_messages[1]["content"][0]["id"] == (
            "tool_123"
        )

        assert serialized_messages[2]["content"][0][
            "tool_use_id"
        ] == "tool_123"

        assert serialized_messages[3]["content"][0]["text"] == (
            "It is 11:18 AM."
        )

    @pytest.mark.asyncio
    async def test_multiple_text_blocks(
        self, summarizer, client, messages
    ):
        client.messages.create.return_value = (
            SimpleNamespace(
                stop_reason="end_turn",
                content=[
                    TextBlock(
                        type="text",
                        text="User prefers Swift.",
                    ),
                    TextBlock(
                        type="text",
                        text="Project is Orion.",
                    ),
                ],
            )
        )

        result = await summarizer.summarize(messages)

        assert result == (
            "User prefers Swift.\nProject is Orion."
        )

    @pytest.mark.asyncio
    async def test_summary_whitespace_removed(
        self, summarizer, client, messages
    ):
        client.messages.create.return_value = (
            make_response(text="  User prefers Swift.  ")
        )

        result = await summarizer.summarize(messages)

        assert result == "User prefers Swift."

    @pytest.mark.parametrize(
        "parameter",
        [
            "max_input_tokens",
            "max_output_tokens",
            "max_summary_tokens",
        ],
    )
    @pytest.mark.parametrize(
        "value",
        [0, -1, True, 1.5],
    )
    def test_invalid_configuration(
        self, client, parameter, value
    ):
        with pytest.raises(ValueError):
            LLMConversationSummarizer(
                client=client,
                token_counter=EstimatedTokenCounter(),
                **{parameter: value},
            )
