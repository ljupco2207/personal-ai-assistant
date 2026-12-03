
from dataclasses import dataclass

from personal_ai_assistant.memory.memory_search_result import (
    MemorySearchResult,
)


@dataclass(frozen=True)
class MemoryContext:
    text: str
    results: tuple[MemorySearchResult, ...] = ()

    @property
    def memory_count(self) -> int:
        return len(self.results)

    @property
    def has_memories(self) -> bool:
        return bool(self.results)

    @property
    def character_count(self) -> int:
        return len(self.text)
