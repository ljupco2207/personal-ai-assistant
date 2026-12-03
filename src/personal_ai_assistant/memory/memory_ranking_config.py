
from dataclasses import dataclass
from math import isclose, isfinite


@dataclass(frozen=True)
class MemoryRankingConfig:
    similarity_weight: float = 0.6
    importance_weight: float = 0.2
    confidence_weight: float = 0.1
    recency_weight: float = 0.1

    min_similarity: float = 0.3
    recency_half_life_days: float = 30.0

    def __post_init__(self) -> None:
        weights = (
            self.similarity_weight,
            self.importance_weight,
            self.confidence_weight,
            self.recency_weight,
        )

        if any(
            not isfinite(weight)
            or not 0 <= weight <= 1
            for weight in weights
        ):
            raise ValueError(
                "Weights must be between 0 and 1"
            )

        if not isclose(
            sum(weights),
            1.0,
            abs_tol=1e-9,
            rel_tol=0.0,
        ):
            raise ValueError(
                "Ranking weights must sum to 1"
            )

        if not 0 <= self.min_similarity <= 1:
            raise ValueError(
                "min_similarity must be between 0 and 1"
            )

        if (
            not isfinite(self.recency_half_life_days)
            or self.recency_half_life_days <= 0
        ):
            raise ValueError(
                "recency_half_life_days must be positive"
            )
