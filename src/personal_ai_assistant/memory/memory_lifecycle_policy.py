
import unicodedata

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from math import isfinite

from personal_ai_assistant.memory.memory_type import (
    MemoryType,
)


@dataclass(frozen=True)
class MemoryLifecyclePolicy:

    single_value_keys: frozenset[str] = field(
        default_factory=lambda: frozenset({
            "current_profession",
            "primary_programming_language",
            "favorite_programming_language",
            "career_transition_goal",
            "preferred_language",
            "python_code_generation_preference",
            "preferred_response_style",
            "current_employer",
            "current_city",
        })
    )

    min_conflict_confidence: float = 0.9

    episodic_ttl_days: int | None = None

    def __post_init__(self) -> None:

        if (
            not isfinite(self.min_conflict_confidence)
            or not 0 <= self.min_conflict_confidence <= 1
        ):
            raise ValueError(
                "min_conflict_confidence "
                "must be between 0 and 1"
            )

        if self.episodic_ttl_days is not None:
            if (
                isinstance(self.episodic_ttl_days, bool)
                or not isinstance(
                    self.episodic_ttl_days, int
                )
                or self.episodic_ttl_days <= 0
            ):
                raise ValueError(
                    "episodic_ttl_days "
                    "must be a positive integer"
                )

    def is_single_valued(
        self,
        memory_type: MemoryType,
        key: str,
    ) -> bool:

        if memory_type == MemoryType.EPISODIC:
            return False

        return key in self.single_value_keys

    def can_supersede(
        self,
        confidence: float,
    ) -> bool:

        return (
            confidence
            >= self.min_conflict_confidence
        )

    def calculate_expiration(
        self,
        memory_type: MemoryType,
        now: datetime,
    ) -> datetime | None:

        if (
            memory_type == MemoryType.EPISODIC
            and self.episodic_ttl_days is not None
        ):
            return now + timedelta(
                days=self.episodic_ttl_days
            )

        return None

    @staticmethod
    def normalize_content(
        content: str,
    ) -> str:

        normalized = unicodedata.normalize(
            "NFKC",
            content,
        )

        return " ".join(
            normalized.casefold().split()
        )

    def is_duplicate(
        self,
        first: str,
        second: str,
    ) -> bool:

        return (
            self.normalize_content(first)
            == self.normalize_content(second)
        )
