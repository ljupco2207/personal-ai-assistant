
from copy import deepcopy
from unittest.mock import AsyncMock, MagicMock

import pytest

from personal_ai_assistant.memory.conversation_summary import (
    ConversationSummary,
)
from personal_ai_assistant.memory.summarization_service import (
    SummarizationService,
)


@pytest.fixture
def store():
    store = MagicMock()
    store.get.return_value = None
    return store


@pytest.fixture
def summarizer():
    summarizer = MagicMock()
    summarizer.summarize = AsyncMock(
        return_value="Updated conversation summary."
    )
    return summarizer


@pytest.fixture
def service(store, summarizer):
    return SummarizationService(
        summarizer=summarizer,
        store=store,
    )


@pytest.fixture
def history():

    messages = []

    for index in range(5):
        messages.extend([
            {
                "role": "user",
                "content": f"Question {index}",
            },
            {
                "role": "assistant",
                "content": f"Answer {index}",
            },
        ])

    return messages


@pytest.fixture
def existing():
    return ConversationSummary(
        user_id="user_1",
        conversation_id="conversation_1",
        content="Previous summary.",
        summarized_message_count=4,
    )


class TestSummarizationService:

    @pytest.mark.asyncio
    async def test_initial_summary(
        self, service, store, summarizer, history
    ):
        result = await service.summarize_until(
            "user_1",
            "conversation_1",
            history,
            4,
        )

        assert result.version == 1
        assert result.summarized_message_count == 4

        summarizer.summarize.assert_awaited_once_with(
            messages=history[:4],
            previous_summary=None,
        )

        store.save.assert_called_once_with(result)

    @pytest.mark.asyncio
    async def test_incremental_summary(
        self,
        service,
        store,
        summarizer,
        history,
        existing,
    ):
        store.get.return_value = existing

        result = await service.summarize_until(
            "user_1",
            "conversation_1",
            history,
            8,
        )

        summarizer.summarize.assert_awaited_once_with(
            messages=history[4:8],
            previous_summary=existing.content,
        )

        assert result.version == 2
        assert result.summarized_message_count == 8
        assert result.created_at == existing.created_at

        store.save.assert_called_once_with(result)

    @pytest.mark.asyncio
    async def test_no_new_messages(
        self,
        service,
        store,
        summarizer,
        history,
        existing,
    ):
        store.get.return_value = existing

        result = await service.summarize_until(
            "user_1",
            "conversation_1",
            history,
            4,
        )

        assert result == existing

        summarizer.summarize.assert_not_awaited()
        store.save.assert_not_called()

    @pytest.mark.asyncio
    async def test_older_target_does_not_reduce_coverage(
        self,
        service,
        store,
        summarizer,
        history,
        existing,
    ):
        store.get.return_value = existing

        result = await service.summarize_until(
            "user_1",
            "conversation_1",
            history,
            2,
        )

        assert result == existing

        summarizer.summarize.assert_not_awaited()
        store.save.assert_not_called()

    @pytest.mark.asyncio
    async def test_zero_target(
        self, service, store, summarizer, history
    ):
        result = await service.summarize_until(
            "user_1",
            "conversation_1",
            history,
            0,
        )

        assert result is None

        summarizer.summarize.assert_not_awaited()
        store.save.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "count",
        [-1, 11, True, 2.5],
    )
    async def test_invalid_target(
        self, service, history, count
    ):
        with pytest.raises(ValueError):
            await service.summarize_until(
                "user_1",
                "conversation_1",
                history,
                count,
            )

    @pytest.mark.asyncio
    async def test_partial_turn_rejected(
        self, service, history
    ):
        with pytest.raises(ValueError):
            await service.summarize_until(
                "user_1",
                "conversation_1",
                history,
                3,
            )

    @pytest.mark.asyncio
    async def test_tool_turn_not_split(
        self, service
    ):
        history = [
            {
                "role": "user",
                "content": "What time is it?",
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "tool_1",
                        "name": "get_current_time",
                        "input": {},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "tool_1",
                        "content": "11:18 AM",
                    }
                ],
            },
            {
                "role": "assistant",
                "content": "It is 11:18 AM.",
            },
        ]

        with pytest.raises(ValueError):
            await service.summarize_until(
                "user_1",
                "conversation_1",
                history,
                2,
            )

        result = await service.summarize_until(
            "user_1",
            "conversation_1",
            history,
            4,
        )

        assert result.summarized_message_count == 4

    @pytest.mark.asyncio
    async def test_summarizer_failure_does_not_save(
        self,
        service,
        store,
        summarizer,
        history,
        existing,
    ):
        store.get.return_value = existing

        summarizer.summarize.side_effect = (
            RuntimeError("API unavailable")
        )

        with pytest.raises(RuntimeError):
            await service.summarize_until(
                "user_1",
                "conversation_1",
                history,
                8,
            )

        store.save.assert_not_called()

        assert existing.summarized_message_count == 4

    @pytest.mark.asyncio
    async def test_storage_failure_propagated(
        self, service, store, history
    ):
        store.save.side_effect = (
            RuntimeError("Database unavailable")
        )

        with pytest.raises(RuntimeError):
            await service.summarize_until(
                "user_1",
                "conversation_1",
                history,
                4,
            )

    @pytest.mark.asyncio
    async def test_empty_generated_summary_rejected(
        self, service, store, summarizer, history
    ):
        summarizer.summarize.return_value = " "

        with pytest.raises(ValueError):
            await service.summarize_until(
                "user_1",
                "conversation_1",
                history,
                4,
            )

        store.save.assert_not_called()

    @pytest.mark.asyncio
    async def test_history_not_modified(
        self, service, history
    ):
        original = deepcopy(history)

        await service.summarize_until(
            "user_1",
            "conversation_1",
            history,
            8,
        )

        assert history == original

    @pytest.mark.asyncio
    async def test_existing_coverage_exceeds_history(
        self, service, store, existing
    ):
        store.get.return_value = existing

        with pytest.raises(ValueError):
            await service.summarize_until(
                "user_1",
                "conversation_1",
                [],
                0,
            )

    @pytest.mark.asyncio
    async def test_get_summary(
        self, service, store, existing
    ):
        store.get.return_value = existing

        result = await service.get_summary(
            "user_1",
            "conversation_1",
        )

        assert result == existing

        store.get.assert_called_once_with(
            "user_1",
            "conversation_1",
        )
