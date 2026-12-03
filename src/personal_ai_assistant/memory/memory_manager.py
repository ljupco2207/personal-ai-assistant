
import asyncio

from typing import Any

from personal_ai_assistant.memory.memory_context import (
    MemoryContext,
)
from personal_ai_assistant.memory.memory_context_builder import (
    MemoryContextBuilder,
)
from personal_ai_assistant.memory.memory_extraction_service import (
    MemoryExtractionService,
)
from personal_ai_assistant.memory.memory_lifecycle_result import (
    MemoryLifecycleResult,
)
from personal_ai_assistant.memory.memory_lifecycle_service import (
    MemoryLifecycleService,
)
from personal_ai_assistant.memory.memory_record import (
    MemoryRecord,
)
from personal_ai_assistant.memory.memory_store import (
    MemoryStore,
)
from personal_ai_assistant.memory.memory_type import (
    MemoryType,
)
from personal_ai_assistant.memory.semantic_memory_retriever import (
    SemanticMemoryRetriever,
)


class MemoryManager:

    def __init__(
        self,
        user_id: str,
        store: MemoryStore,
        retriever: SemanticMemoryRetriever,
        context_builder: MemoryContextBuilder,
        extraction_service: MemoryExtractionService,
        lifecycle_service: MemoryLifecycleService,
        retrieval_k: int = 5,
    ) -> None:

        if not user_id.strip():
            raise ValueError(
                "user_id must not be empty"
            )

        if (
            isinstance(retrieval_k, bool)
            or not isinstance(retrieval_k, int)
            or retrieval_k <= 0
        ):
            raise ValueError(
                "retrieval_k must be a positive integer"
            )

        self.user_id = user_id
        self.store = store
        self.retriever = retriever
        self.context_builder = context_builder
        self.extraction_service = extraction_service
        self.lifecycle_service = lifecycle_service
        self.retrieval_k = retrieval_k

    async def retrieve_context(
        self,
        query: str,
        memory_type: MemoryType | None = None,
    ) -> MemoryContext:

        if not query.strip():
            raise ValueError(
                "query must not be empty"
            )

        results = await asyncio.to_thread(
            self.retriever.retrieve,
            user_id=self.user_id,
            query=query,
            k=self.retrieval_k,
            memory_type=memory_type,
        )

        return self.context_builder.build(
            results=results,
        )

    async def learn(
        self,
        conversation_id: str,
        messages: list[dict[str, Any]],
    ) -> list[MemoryRecord]:

        if not conversation_id.strip():
            raise ValueError(
                "conversation_id must not be empty"
            )

        return await self.extraction_service.extract_and_store(
            user_id=self.user_id,
            conversation_id=conversation_id,
            messages=messages,
        )

    async def list_memories(
        self,
        memory_type: MemoryType | None = None,
        active_only: bool = True,
    ) -> list[MemoryRecord]:

        return await asyncio.to_thread(
            self.store.list_memories,
            user_id=self.user_id,
            memory_type=memory_type,
            active_only=active_only,
        )

    async def delete_memory(
        self,
        memory_id: str,
    ) -> MemoryLifecycleResult:

        if not memory_id.strip():
            raise ValueError(
                "memory_id must not be empty"
            )

        return await asyncio.to_thread(
            self.lifecycle_service.delete,
            user_id=self.user_id,
            memory_id=memory_id,
        )

    async def deactivate_memory(
        self,
        memory_id: str,
    ) -> MemoryLifecycleResult:

        if not memory_id.strip():
            raise ValueError(
                "memory_id must not be empty"
            )

        return await asyncio.to_thread(
            self.lifecycle_service.deactivate,
            user_id=self.user_id,
            memory_id=memory_id,
        )

    async def expire_memories(self) -> int:

        return await asyncio.to_thread(
            self.lifecycle_service.expire_memories,
            user_id=self.user_id,
        )
