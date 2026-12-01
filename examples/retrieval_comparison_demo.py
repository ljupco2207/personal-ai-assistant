
from pathlib import Path

from personal_ai_assistant.rag.chroma_vector_store import (
    ChromaVectorStore,
)
from personal_ai_assistant.rag.local_embedding_provider import (
    LocalEmbeddingProvider,
)
from personal_ai_assistant.rag.document_loader import (
    DocumentLoader,
)
from personal_ai_assistant.rag.text_chunker import (
    TextChunker,
)
from personal_ai_assistant.rag.document_ingestion import (
    DocumentIngestionService,
)
from personal_ai_assistant.rag.document_indexing import (
    DocumentIndexingService,
)
from personal_ai_assistant.rag.retriever import (
    SemanticRetriever,
)
from personal_ai_assistant.rag.keyword_retriever import (
    KeywordRetriever,
)
from personal_ai_assistant.rag.vector_store import (
    SearchResult,
)

from personal_ai_assistant.rag.rank_fusion import (
    ReciprocalRankFusion,
)
from personal_ai_assistant.rag.hybrid_retriever import (
    HybridRetriever,
)
from personal_ai_assistant.rag.cross_encoder_reranker import (
    CrossEncoderReranker,
)
from personal_ai_assistant.rag.reranking_retriever import (
    RerankingRetriever,
)


def print_results(
    title: str,
    results: list[SearchResult]
) -> None:
    print(f"\n--- {title} ---")

    if not results:
        print("No matching documents.")
        return

    for rank, result in enumerate(results, start=1):
        print(
            f"{rank}. "
            f"{Path(result.chunk.source).name} "
            f"| Score: {result.score:.4f}"
        )


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    workspace = root / "assistant_workspace"

    provider = LocalEmbeddingProvider()

    store = ChromaVectorStore(
        path=root / "data" / "chroma",
        model_id=provider.model_id,
        dimensions=provider.dimensions
    )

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

    indexing.synchronize(workspace)

    chunks = ingestion.ingest_directory(workspace)

    semantic = SemanticRetriever(
        embedding_provider=provider,
        vector_store=store
    )

    keyword = KeywordRetriever(chunks)

    hybrid = HybridRetriever(
        semantic_retriever=semantic,
        keyword_retriever=keyword,
        rank_fusion=ReciprocalRankFusion(),
        candidate_k=20
    )

    reranker = CrossEncoderReranker()

    reranking = RerankingRetriever(
        retriever=hybrid,
        reranker=reranker,
        candidate_k=20
    )

    print("Retrieval Comparison Demo")
    print(f"Indexed chunks: {store.count()}")
    print("Type /exit to quit.")

    while True:
        query = input("\nSearch: ").strip()

        if query.lower() == "/exit":
            break

        if not query:
            continue

        print_results(
            "Semantic Search",
            semantic.retrieve(query, k=3)
        )

        print_results(
            "BM25 Keyword Search",
            keyword.retrieve(query, k=3)
        )

        print_results(
            "Hybrid Search (RRF)",
            hybrid.retrieve(query, k=3)
        )

        print_results(
            "Hybrid Search + Cross-Encoder Reranking",
            reranking.retrieve(query, k=3)
        )


if __name__ == "__main__":
    main()
