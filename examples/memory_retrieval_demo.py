
from pathlib import Path
from time import perf_counter

from personal_ai_assistant.memory.sqlite_memory_store import (
    SQLiteMemoryStore,
)
from personal_ai_assistant.memory.semantic_memory_retriever import (
    SemanticMemoryRetriever,
)
from personal_ai_assistant.memory.memory_ranker import (
    MemoryRanker,
)
from personal_ai_assistant.memory.memory_ranking_config import (
    MemoryRankingConfig,
)
from personal_ai_assistant.memory.memory_context_builder import (
    MemoryContextBuilder,
)
from personal_ai_assistant.rag.local_embedding_provider import (
    LocalEmbeddingProvider,
)


def main() -> None:

    project_root = Path(__file__).resolve().parents[1]

    database_path = (
        project_root / "data" / "memory_demo.db"
    )

    if not database_path.exists():
        print("Run memory_extraction_demo.py first.")
        return

    store = SQLiteMemoryStore(
        path=database_path,
    )

    user_id = "demo_user"

    print(
        f"Available memories: {store.count(user_id)}"
    )

    embedding_provider = LocalEmbeddingProvider()

    
    config = MemoryRankingConfig(
        similarity_weight=0.75,
        importance_weight=0.10,
        confidence_weight=0.10,
        recency_weight=0.05,
        min_similarity=0.3,
        recency_half_life_days=30.0,
    )

    retriever = SemanticMemoryRetriever(
        store=store,
        embedding_provider=embedding_provider,
        ranker=MemoryRanker(config=config),
    )

    builder = MemoryContextBuilder(
        max_characters=4000,
    )

    queries = [
        "Help me prepare for an AI engineering interview",
        "What programming language do I prefer?",
        "Generate a Python function for me",
        "What courses have I completed?",
        "What is my current profession?",
        "What is the best beach in Greece?",
    ]

    for query in queries:

        print("\n" + "=" * 70)
        print(f"Query: {query}")

        started = perf_counter()

        results = retriever.retrieve(
            user_id=user_id,
            query=query,
            k=3,
        )

        context = builder.build(results)

        duration_ms = (
            perf_counter() - started
        ) * 1000

        print(f"Retrieved: {len(results)}")
        print(f"Duration: {duration_ms:.2f} ms")

        for index, result in enumerate(
            results,
            start=1,
        ):

            memory = result.memory

            print(f"\n{index}. {memory.key}")
            print(f"Content: {memory.content}")
            print(f"Type: {memory.memory_type.value}")
            print(f"Similarity: {result.similarity:.4f}")
            print(f"Importance: {memory.importance:.4f}")
            print(f"Confidence: {memory.confidence:.4f}")
            print(f"Recency: {result.recency:.4f}")
            print(f"Final score: {result.score:.4f}")

        print(
            f"\nContext memories: {context.memory_count}"
        )

        print(
            f"Context characters: {context.character_count}"
        )

        if not context.has_memories:
            print("No relevant memories found.")


if __name__ == "__main__":
    main()
