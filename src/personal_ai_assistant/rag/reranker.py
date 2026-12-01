
from typing import Protocol

from personal_ai_assistant.rag.vector_store import (
    SearchResult,
)


class Reranker(Protocol):

    def rerank(
        self,
        query: str,
        results: list[SearchResult],
        k: int = 5
    ) -> list[SearchResult]:
        ...
