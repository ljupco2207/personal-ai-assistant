
import math
from typing import Protocol

from personal_ai_assistant.rag.embedding_provider import (
    EmbeddingProvider,
)
from personal_ai_assistant.rag.vector_store import (
    VectorStore,
    SearchResult,
)


class Retriever(Protocol):

    def retrieve(
        self,
        query: str,
        k: int = 5
    ) -> list[SearchResult]:
        ...


class SemanticRetriever:

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        vector_store: VectorStore,
        min_score: float | None = None
    ) -> None:
        if min_score is not None:
            if not math.isfinite(min_score):
                raise ValueError("Score must be finite")

            if not -1.0 <= min_score <= 1.0:
                raise ValueError("Invalid minimum score")

        self._embedding_provider = embedding_provider
        self._vector_store = vector_store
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

        embedding = self._embedding_provider.embed(
            [query]
        )[0]

        results = self._vector_store.search(
            query_embedding=embedding,
            k=k
        )

        if self._min_score is not None:
            results = [
                result
                for result in results
                if result.score >= self._min_score
            ]

        return results
