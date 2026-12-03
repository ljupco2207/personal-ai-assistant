
from pathlib import Path

from anthropic import AsyncAnthropic

from personal_ai_assistant.memory.llm_memory_extractor import (
    LLMMemoryExtractor,
)
from personal_ai_assistant.memory.memory_candidate_filter import (
    MemoryCandidateFilter,
)
from personal_ai_assistant.memory.memory_context_builder import (
    MemoryContextBuilder,
)
from personal_ai_assistant.memory.memory_extraction_service import (
    MemoryExtractionService,
)
from personal_ai_assistant.memory.memory_lifecycle_policy import (
    MemoryLifecyclePolicy,
)
from personal_ai_assistant.memory.memory_lifecycle_service import (
    MemoryLifecycleService,
)
from personal_ai_assistant.memory.memory_manager import (
    MemoryManager,
)
from personal_ai_assistant.memory.memory_ranker import (
    MemoryRanker,
)
from personal_ai_assistant.memory.memory_ranking_config import (
    MemoryRankingConfig,
)
from personal_ai_assistant.memory.semantic_memory_retriever import (
    SemanticMemoryRetriever,
)
from personal_ai_assistant.memory.sqlite_memory_store import (
    SQLiteMemoryStore,
)
from personal_ai_assistant.rag.embedding_provider import (
    EmbeddingProvider,
)
from personal_ai_assistant.rag.local_embedding_provider import (
    LocalEmbeddingProvider,
)


def build_memory_manager(
    client: AsyncAnthropic,
    database_path: Path,
    user_id: str,
    model: str = "claude-haiku-4-5",
    embedding_provider: EmbeddingProvider | None = None,
    retrieval_k: int = 5,
    max_context_characters: int = 4000,
) -> MemoryManager:

    store = SQLiteMemoryStore(
        path=database_path,
    )

    provider = (
        embedding_provider
        if embedding_provider is not None
        else LocalEmbeddingProvider()
    )

    lifecycle_policy = MemoryLifecyclePolicy(
        min_conflict_confidence=0.9,
        episodic_ttl_days=None,
    )

    lifecycle_service = MemoryLifecycleService(
        store=store,
        policy=lifecycle_policy,
    )

    extractor = LLMMemoryExtractor(
        client=client,
        model=model,
        max_output_tokens=2048,
        max_input_characters=20_000,
    )

    candidate_filter = MemoryCandidateFilter(
        min_importance=0.6,
        min_confidence=0.8,
    )

    extraction_service = MemoryExtractionService(
        extractor=extractor,
        candidate_filter=candidate_filter,
        store=store,
        lifecycle_service=lifecycle_service,
    )

    ranking_config = MemoryRankingConfig(
        similarity_weight=0.6,
        importance_weight=0.2,
        confidence_weight=0.1,
        recency_weight=0.1,
        min_similarity=0.3,
        recency_half_life_days=30.0,
    )

    ranker = MemoryRanker(
        config=ranking_config,
    )

    retriever = SemanticMemoryRetriever(
        store=store,
        embedding_provider=provider,
        ranker=ranker,
    )

    context_builder = MemoryContextBuilder(
        max_characters=max_context_characters,
    )

    return MemoryManager(
        user_id=user_id,
        store=store,
        retriever=retriever,
        context_builder=context_builder,
        extraction_service=extraction_service,
        lifecycle_service=lifecycle_service,
        retrieval_k=retrieval_k,
    )
