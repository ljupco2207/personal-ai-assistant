
from dataclasses import dataclass
from math import isfinite

from personal_ai_assistant.memory.memory_record import (
    MemoryRecord,
)


@dataclass(frozen=True)
class MemorySearchResult:
    memory: MemoryRecord
    similarity: float
    recency: float
    score: float

    def __post_init__(self) -> None:
        values = {
            "similarity": self.similarity,
            "recency": self.recency,
            "score": self.score,
        }

        for name, value in values.items():
            if not isfinite(value) or not 0 <= value <= 1:
                raise ValueError(
                    f"{name} must be between 0 and 1"
                )
