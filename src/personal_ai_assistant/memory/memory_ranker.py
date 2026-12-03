
from datetime import datetime, timezone
from math import isfinite

from personal_ai_assistant.memory.memory_record import (
    MemoryRecord,
)
from personal_ai_assistant.memory.memory_ranking_config import (
    MemoryRankingConfig,
)
from personal_ai_assistant.memory.memory_search_result import (
    MemorySearchResult,
)


class MemoryRanker:

    def __init__(
        self,
        config: MemoryRankingConfig | None = None,
    ) -> None:

        self.config = (
            config
            if config is not None
            else MemoryRankingConfig()
        )

    def rank(
        self,
        candidates: list[tuple[MemoryRecord, float]],
        k: int = 5,
        now: datetime | None = None,
    ) -> list[MemorySearchResult]:

        if (
            isinstance(k, bool)
            or not isinstance(k, int)
            or k <= 0
        ):
            raise ValueError(
                "k must be a positive integer"
            )

        current_time = (
            now
            if now is not None
            else datetime.now(timezone.utc)
        )

        if (
            current_time.tzinfo is None
            or current_time.utcoffset() is None
        ):
            raise ValueError(
                "now must be timezone-aware"
            )

        results: list[MemorySearchResult] = []

        for memory, similarity in candidates:

            if (
                not isfinite(similarity)
                or not -1 <= similarity <= 1
            ):
                raise ValueError(
                    "Invalid cosine similarity"
                )

            if not memory.is_available(current_time):
                continue

            if similarity < self.config.min_similarity:
                continue

            recency = self.calculate_recency(
                memory=memory,
                now=current_time,
            )

            score = (
                self.config.similarity_weight
                * similarity
                + self.config.importance_weight
                * memory.importance
                + self.config.confidence_weight
                * memory.confidence
                + self.config.recency_weight
                * recency
            )

            results.append(
                MemorySearchResult(
                    memory=memory,
                    similarity=similarity,
                    recency=recency,
                    score=min(1.0, max(0.0, score)),
                )
            )

        results.sort(
            key=lambda result: (
                -result.score,
                -result.similarity,
                result.memory.memory_id,
            )
        )

        return results[:k]

    def calculate_recency(
        self,
        memory: MemoryRecord,
        now: datetime,
    ) -> float:

        age_seconds = max(
            0.0,
            (now - memory.updated_at).total_seconds(),
        )

        age_days = age_seconds / 86_400

        return 2 ** (
            -age_days
            / self.config.recency_half_life_days
        )
