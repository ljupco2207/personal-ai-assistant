
import asyncio

from typing import Any

from personal_ai_assistant.memory.memory_candidate_filter import (
    MemoryCandidateFilter,
)
from personal_ai_assistant.memory.memory_extractor import (
    MemoryExtractor,
)
from personal_ai_assistant.memory.memory_record import (
    MemoryRecord,
)
from personal_ai_assistant.memory.memory_store import (
    MemoryStore,
)
from personal_ai_assistant.memory.memory_lifecycle_service import (
    MemoryLifecycleService,
)


class MemoryExtractionService:

    def __init__(
        self,
        extractor: MemoryExtractor,
        candidate_filter: MemoryCandidateFilter,
        store: MemoryStore,
        lifecycle_service: MemoryLifecycleService | None = None,
    ) -> None:

        self.extractor = extractor
        self.candidate_filter = candidate_filter
        self.store = store
        self.lifecycle_service = lifecycle_service

    async def extract_and_store(
        self,
        user_id: str,
        conversation_id: str,
        messages: list[dict[str, Any]],
    ) -> list[MemoryRecord]:

        if not user_id.strip():
            raise ValueError(
                "user_id must not be empty"
            )

        if not conversation_id.strip():
            raise ValueError(
                "conversation_id must not be empty"
            )

        user_messages = [
            message["content"]
            for message in messages
            if message.get("role") == "user"
            and isinstance(
                message.get("content"), str
            )
            and message["content"].strip()
        ]

        if not user_messages:
            return []

        candidates = await self.extractor.extract(
            user_messages=user_messages,
        )

        accepted_candidates = (
            self.candidate_filter.filter(
                candidates=candidates,
                user_messages=user_messages,
            )
        )

        stored_memories: list[MemoryRecord] = []

        for candidate in accepted_candidates:

            if self.lifecycle_service is not None:

                result = await asyncio.to_thread(
                    self.lifecycle_service.apply_candidate,
                    user_id=user_id,
                    conversation_id=conversation_id,
                    candidate=candidate,
                )

                if (
                    result.changed
                    and result.memory is not None
                ):
                    stored_memories.append(
                        result.memory
                    )

                continue

            memory = MemoryRecord(
                user_id=user_id,
                memory_type=candidate.memory_type,
                key=candidate.key,
                content=candidate.content,
                importance=candidate.importance,
                confidence=candidate.confidence,
                source_conversation_id=conversation_id,
            )

            await asyncio.to_thread(
                self.store.upsert,
                memory,
            )

            stored_memories.append(memory)

        return stored_memories
