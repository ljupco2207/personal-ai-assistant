
import math

from personal_ai_assistant.rag.retriever import (
    Retriever,
)
from personal_ai_assistant.rag.reranker import (
    Reranker,
)
from personal_ai_assistant.rag.vector_store import (
    SearchResult,
)


class RerankingRetriever:

    def __init__(
        self,
        retriever: Retriever,
        reranker: Reranker,
        candidate_k: int = 20,
        min_score: float | None = None
    ) -> None:
        if candidate_k <= 0:
            raise ValueError(
                "Candidate count must be positive"
            )

        if (
            min_score is not None
            and not math.isfinite(min_score)
        ):
            raise ValueError(
                "Minimum score must be finite"
            )

        self._retriever = retriever
        self._reranker = reranker
        self._candidate_k = candidate_k
        self._min_score = min_score

    def retrieve(
        self,
        query: str,
        k: int = 5
    ) -> list[SearchResult]:
        query = query.strip()

        if not query:
            raise ValueError("Query must not be empty")

        if k <= 0:
            raise ValueError("k must be positive")

        candidates = self._retriever.retrieve(
            query,
            k=max(k, self._candidate_k)
        )

        if not candidates:
            return []

        results = self._reranker.rerank(
            query=query,
            results=candidates,
            k=k
        )

        if self._min_score is not None:
            results = [
                result
                for result in results
                if result.score >= self._min_score
            ]

        return results
