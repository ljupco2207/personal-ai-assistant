from personal_ai_assistant.memory.memory_record import MemoryRecord
from personal_ai_assistant.memory.memory_type import MemoryType


class InMemoryMemoryStore:

    def __init__(self) -> None:
        self._memories: dict[
            tuple[str, str], MemoryRecord
        ] = {}

    def upsert(self, memory: MemoryRecord) -> None:
        key = (memory.user_id, memory.memory_id)
        self._memories[key] = memory

    def get(
        self,
        user_id: str,
        memory_id: str,
    ) -> MemoryRecord | None:
        return self._memories.get(
            (user_id, memory_id)
        )

    def list_memories(
        self,
        user_id: str,
        memory_type: MemoryType | None = None,
        active_only: bool = True,
    ) -> list[MemoryRecord]:

        memories = [
            memory
            for memory in self._memories.values()
            if memory.user_id == user_id
        ]

        if memory_type is not None:
            memories = [
                memory
                for memory in memories
                if memory.memory_type == memory_type
            ]

        if active_only:
            memories = [
                memory
                for memory in memories
                if memory.is_available()
            ]

        return sorted(
            memories,
            key=lambda memory: memory.updated_at,
            reverse=True,
        )

    def delete(
        self,
        user_id: str,
        memory_id: str,
    ) -> bool:
        return self._memories.pop(
            (user_id, memory_id),
            None,
        ) is not None

    def count(
        self,
        user_id: str,
        active_only: bool = True,
    ) -> int:
        return len(
            self.list_memories(
                user_id=user_id,
                active_only=active_only,
            )
        )