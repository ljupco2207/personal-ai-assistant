from typing import Protocol

from personal_ai_assistant.memory.memory_record import MemoryRecord
from personal_ai_assistant.memory.memory_type import MemoryType


class MemoryStore(Protocol):

    def upsert(self, memory: MemoryRecord) -> None:
        ...

    def get(
        self,
        user_id: str,
        memory_id: str,
    ) -> MemoryRecord | None:
        ...

    def list_memories(
        self,
        user_id: str,
        memory_type: MemoryType | None = None,
        active_only: bool = True,
    ) -> list[MemoryRecord]:
        ...

    def delete(
        self,
        user_id: str,
        memory_id: str,
    ) -> bool:
        ...

    def count(
        self,
        user_id: str,
        active_only: bool = True,
    ) -> int:
        ...