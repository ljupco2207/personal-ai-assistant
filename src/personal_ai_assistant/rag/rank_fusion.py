
import math

from personal_ai_assistant.rag.vector_store import (
    SearchResult,
)


class ReciprocalRankFusion:

    def __init__(
        self,
        rank_constant: float = 60.0
    ) -> None:
        if (
            not math.isfinite(rank_constant)
            or rank_constant <= 0
        ):
            raise ValueError(
                "Rank constant must be positive and finite"
            )

        self._rank_constant = rank_constant

    def fuse(
        self,
        rankings: list[list[SearchResult]],
        k: int = 5
    ) -> list[SearchResult]:
        if k <= 0:
            raise ValueError("k must be positive")

        scores: dict[str, float] = {}
        documents: dict[str, SearchResult] = {}

        for ranking in rankings:
            seen_ids: set[str] = set()

            for rank, result in enumerate(
                ranking,
                start=1
            ):
                chunk_id = result.chunk.chunk_id

                if chunk_id in seen_ids:
                    continue

                seen_ids.add(chunk_id)

                contribution = 1.0 / (
                    self._rank_constant + rank
                )

                scores[chunk_id] = (
                    scores.get(chunk_id, 0.0)
                    + contribution
                )

                documents.setdefault(
                    chunk_id,
                    result
                )

        results = [
            SearchResult(
                chunk=documents[chunk_id].chunk,
                score=score
            )
            for chunk_id, score in scores.items()
        ]

        results.sort(
            key=lambda result: (
                -result.score,
                result.chunk.chunk_id
            )
        )

        return results[:k]
