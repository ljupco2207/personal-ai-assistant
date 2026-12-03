
import asyncio

from dataclasses import replace
from datetime import datetime, timezone
from typing import Any

from personal_ai_assistant.memory.conversation_summary import (
    ConversationSummary,
)
from personal_ai_assistant.memory.conversation_summarizer import (
    ConversationSummarizer,
)
from personal_ai_assistant.memory.summary_store import (
    SummaryStore,
)


class SummarizationService:

    def __init__(
        self,
        summarizer: ConversationSummarizer,
        store: SummaryStore,
    ) -> None:

        self.summarizer = summarizer
        self.store = store

    async def get_summary(
        self,
        user_id: str,
        conversation_id: str,
    ) -> ConversationSummary | None:

        return await asyncio.to_thread(
            self.store.get,
            user_id,
            conversation_id,
        )

    async def summarize_until(
        self,
        user_id: str,
        conversation_id: str,
        history: list[dict[str, Any]],
        target_message_count: int,
    ) -> ConversationSummary | None:

        self._validate_boundary(
            history,
            target_message_count,
        )

        existing = await self.get_summary(
            user_id,
            conversation_id,
        )

        previous_count = 0
        previous_content = None

        if existing is not None:

            self._validate_boundary(
                history,
                existing.summarized_message_count,
            )

            previous_count = (
                existing.summarized_message_count
            )

            previous_content = existing.content

        # Nothing new needs to be summarized.
        if target_message_count <= previous_count:
            return existing

        new_messages = history[
            previous_count:target_message_count
        ]

        content = await self.summarizer.summarize(
            messages=new_messages,
            previous_summary=previous_content,
        )

        now = datetime.now(timezone.utc)

        if existing is None:

            summary = ConversationSummary(
                user_id=user_id,
                conversation_id=conversation_id,
                content=content,
                summarized_message_count=(
                    target_message_count
                ),
                version=1,
                created_at=now,
                updated_at=now,
            )

        else:

            summary = replace(
                existing,
                content=content,
                summarized_message_count=(
                    target_message_count
                ),
                version=existing.version + 1,
                updated_at=now,
            )

        # Persist only after successful generation
        # and model validation.
        await asyncio.to_thread(
            self.store.save,
            summary,
        )

        return summary

    @staticmethod
    def _validate_boundary(
        history: list[dict[str, Any]],
        count: int,
    ) -> None:

        if (
            isinstance(count, bool)
            or not isinstance(count, int)
            or count < 0
            or count > len(history)
        ):
            raise ValueError(
                "Invalid summary coverage boundary"
            )

        if count == 0:
            return

        first_message = history[0]

        if not (
            first_message["role"] == "user"
            and isinstance(
                first_message["content"], str
            )
        ):
            raise ValueError(
                "History must begin with a user message"
            )

        last_covered_message = history[count - 1]

        if last_covered_message["role"] != "assistant":
            raise ValueError(
                "Summary must end with an assistant message"
            )

        if count < len(history):

            next_message = history[count]

            if not (
                next_message["role"] == "user"
                and isinstance(
                    next_message["content"], str
                )
            ):
                raise ValueError(
                    "Summary boundary splits a user turn"
                )
