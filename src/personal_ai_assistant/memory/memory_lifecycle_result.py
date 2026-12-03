
from dataclasses import dataclass

from personal_ai_assistant.memory.memory_operation import (
    MemoryOperation,
)
from personal_ai_assistant.memory.memory_record import (
    MemoryRecord,
)


@dataclass(frozen=True)
class MemoryLifecycleResult:
    operation: MemoryOperation
    memory: MemoryRecord | None
    reason: str
    superseded_memory_ids: tuple[str, ...] = ()

    @property
    def changed(self) -> bool:
        return self.operation != MemoryOperation.NOOP
