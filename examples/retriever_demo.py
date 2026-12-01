
from pathlib import Path

from personal_ai_assistant.rag.chroma_vector_store import (
    ChromaVectorStore,
)
from personal_ai_assistant.rag.local_embedding_provider import (
    LocalEmbeddingProvider,
)
from personal_ai_assistant.rag.retriever import (
    SemanticRetriever,
)
from personal_ai_assistant.rag.context_builder import (
    ContextBuilder,
)


def main() -> None:
    root = Path(__file__).resolve().parents[1]

    provider = LocalEmbeddingProvider()

    store = ChromaVectorStore(
        path=root / "data" / "chroma",
        model_id=provider.model_id,
        dimensions=provider.dimensions
    )

    retriever = SemanticRetriever(
        embedding_provider=provider,
        vector_store=store
    )

    context_builder = ContextBuilder(
        max_characters=12000
    )

    query = "How can I prevent data races?"

    results = retriever.retrieve(query, k=3)

    context = context_builder.build(results)

    print(f"Question: {query}")
    print(f"Retrieved chunks: {len(results)}")

    print("\n--- Generated Context ---")
    print(context.text)

    print("\n--- Source References ---")

    for source in context.sources:
        print(
            f"[{source.source_id}] "
            f"{Path(source.source).name} "
            f"| Score: {source.score:.4f}"
        )


if __name__ == "__main__":
    main()
