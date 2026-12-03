
from collections.abc import Callable
from typing import Protocol, TypeVar

from personal_ai_assistant.memory.memory_record import (
    MemoryRecord,
)
from personal_ai_assistant.memory.memory_store import (
    MemoryStore,
)


T = TypeVar("T")


class TransactionalMemoryStore(
    MemoryStore,
    Protocol,
):

    def mutate_memories(
        self,
        user_id: str,
        mutation: Callable[
            [list[MemoryRecord]],
            tuple[list[MemoryRecord], T],
        ],
    ) -> T:
        ...
