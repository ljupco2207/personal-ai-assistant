
from pathlib import Path

from personal_ai_assistant.rag.chroma_vector_store import (
    ChromaVectorStore,
)
from personal_ai_assistant.rag.document_ingestion import (
    DocumentIngestionService,
)
from personal_ai_assistant.rag.document_loader import (
    DocumentLoader,
)
from personal_ai_assistant.rag.local_embedding_provider import (
    LocalEmbeddingProvider,
)
from personal_ai_assistant.rag.text_chunker import TextChunker
from personal_ai_assistant.rag.document_indexing import (
    DocumentIndexingService,
)


def main() -> None:
    root = Path(__file__).resolve().parents[1]

    provider = LocalEmbeddingProvider()

    store = ChromaVectorStore(
        path=root / "data" / "chroma",
        model_id=provider.model_id,
        dimensions=provider.dimensions
    )

    print(f"Existing chunks: {store.count()}")

    ingestion = DocumentIngestionService(
        loader=DocumentLoader(),
        chunker=TextChunker(
            model_name=provider.model_id
        )
    )

    indexing = DocumentIndexingService(
        ingestion=ingestion,
        embedding_provider=provider,
        vector_store=store
    )

    result = indexing.synchronize(
        root / "assistant_workspace"
    )

    print("\nIndexing completed:")
    print(f"Added: {result.added}")
    print(f"Removed: {result.removed}")
    print(f"Unchanged: {result.unchanged}")
    print(f"Total: {result.total}")

    while True:
        query = input("\nSearch: ").strip()

        if query.lower() == "/exit":
            break

        if not query:
            continue

        embedding = provider.embed([query])[0]

        results = store.search(embedding, k=3)

        for rank, result in enumerate(results, start=1):
            print(f"\nRank: {rank}")
            print(f"Score: {result.score:.4f}")
            print(f"Source: {Path(result.chunk.source).name}")
            print(f"Text: {result.chunk.text}")


if __name__ == "__main__":
    main()
