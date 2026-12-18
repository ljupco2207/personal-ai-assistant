"""Compose existing scoped retrievers, RRF and optional reranking."""
import asyncio
from personal_ai_assistant.capstone.models import Message
from personal_ai_assistant.rag.query_transformation import QueryPlan, QueryStrategy, QueryTransformer
from personal_ai_assistant.rag.retriever import Retriever
from personal_ai_assistant.rag.rank_fusion import ReciprocalRankFusion
from personal_ai_assistant.rag.reranker import Reranker
from personal_ai_assistant.rag.vector_store import SearchResult


class TransformedRetriever:
    def __init__(self, retriever: Retriever, transformer: QueryTransformer,
                 *, dense_retriever: Retriever | None = None,
                 reranker: Reranker | None = None, candidate_k: int = 20,
                 rank_fusion: ReciprocalRankFusion | None = None):
        if candidate_k <= 0:
            raise ValueError('Candidate count must be positive')
        self.retriever = retriever
        self.transformer = transformer
        self.dense_retriever = dense_retriever
        self.reranker = reranker
        self.candidate_k = candidate_k
        self.fusion = rank_fusion or ReciprocalRankFusion()

    async def retrieve(self, query: str, k: int = 5, *,
                       strategy: QueryStrategy = QueryStrategy.DIRECT,
                       history: tuple[Message, ...] = ()) -> list[SearchResult]:
        if k <= 0:
            raise ValueError('k must be positive')
        strategy = QueryStrategy(strategy)
        if strategy == QueryStrategy.HYDE and self.dense_retriever is None:
            raise ValueError('HyDE requires a scoped dense retriever')
        plan = await self.transformer.transform(query, strategy, history)
        return await self.retrieve_plan(plan, k)

    async def retrieve_plan(self, plan: QueryPlan, k: int = 5) -> list[SearchResult]:
        """Execute a previously generated plan without a second LLM request."""
        if k <= 0:
            raise ValueError('k must be positive')
        if plan.hypothetical is not None and self.dense_retriever is None:
            raise ValueError('HyDE requires a scoped dense retriever')
        if plan.strategy == QueryStrategy.DIRECT:
            return await asyncio.to_thread(self.retriever.retrieve, plan.original, k)
        candidate_k = max(k, self.candidate_k)
        # Sequential calls avoid assuming shared embedding/store clients are thread-safe.
        rankings = []
        for text in plan.queries:
            rankings.append(await asyncio.to_thread(self.retriever.retrieve, text, candidate_k))
        if plan.hypothetical is not None:
            rankings.append(await asyncio.to_thread(self.dense_retriever.retrieve, plan.hypothetical, candidate_k))
        results = self.fusion.fuse(rankings, k=candidate_k if self.reranker else k)
        if self.reranker and results:
            results = await asyncio.to_thread(self.reranker.rerank, plan.original, results, k)
        return results
