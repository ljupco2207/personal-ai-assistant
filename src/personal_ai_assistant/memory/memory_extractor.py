from typing import Protocol

from personal_ai_assistant.memory.memory_candidate import (
    MemoryCandidate,
)


class MemoryExtractor(Protocol):

    async def extract(
        self,
        user_messages: list[str],
    ) -> list[MemoryCandidate]:
        ...