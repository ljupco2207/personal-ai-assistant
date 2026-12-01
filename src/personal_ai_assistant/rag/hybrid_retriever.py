
from personal_ai_assistant.rag.retriever import (
    Retriever,
)
from personal_ai_assistant.rag.rank_fusion import (
    ReciprocalRankFusion,
)
from personal_ai_assistant.rag.vector_store import (
    SearchResult,
)


class HybridRetriever:

    def __init__(
        self,
        semantic_retriever: Retriever,
        keyword_retriever: Retriever,
        rank_fusion: ReciprocalRankFusion,
        candidate_k: int = 20
    ) -> None:
        if candidate_k <= 0:
            raise ValueError(
                "Candidate count must be positive"
            )

        self._semantic_retriever = semantic_retriever
        self._keyword_retriever = keyword_retriever
        self._rank_fusion = rank_fusion
        self._candidate_k = candidate_k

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

        candidate_k = max(
            k,
            self._candidate_k
        )

        semantic_results = (
            self._semantic_retriever.retrieve(
                query,
                k=candidate_k
            )
        )

        keyword_results = (
            self._keyword_retriever.retrieve(
                query,
                k=candidate_k
            )
        )

        return self._rank_fusion.fuse(
            rankings=[
                semantic_results,
                keyword_results
            ],
            k=k
        )
