
from pathlib import Path

from personal_ai_assistant.rag.local_embedding_provider import (
    LocalEmbeddingProvider,
)
from personal_ai_assistant.rag.chroma_vector_store import (
    ChromaVectorStore,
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
    Retriever,
    SemanticRetriever,
)
from personal_ai_assistant.rag.keyword_retriever import (
    KeywordRetriever,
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
from personal_ai_assistant.evaluation.rag_benchmark import (
    build_rag_benchmark,
)
from personal_ai_assistant.evaluation.retrieval_evaluator import (
    RetrievalEvaluator,
    EvaluationReport,
)


def print_report(report: EvaluationReport) -> None:

    print(f"\n--- {report.retriever_name} ---")

    metrics = report.average_metrics

    if metrics is not None:
        print(f"Precision@{report.k}: {metrics.precision:.4f}")
        print(f"Recall@{report.k}:    {metrics.recall:.4f}")
        print(f"Hit Rate@{report.k}:  {metrics.hit:.4f}")
        print(f"MRR@{report.k}:       {metrics.reciprocal_rank:.4f}")
        print(f"MAP@{report.k}:       {metrics.average_precision:.4f}")
        print(f"nDCG@{report.k}:      {metrics.ndcg:.4f}")

    print(f"Average latency: {report.average_latency_ms:.2f} ms")
    print(f"P50 latency:     {report.p50_latency_ms:.2f} ms")
    print(f"P95 latency:     {report.p95_latency_ms:.2f} ms")
    print(f"P99 latency:     {report.p99_latency_ms:.2f} ms")
    print(f"Max latency:     {report.max_latency_ms:.2f} ms")

    empty_rate = report.empty_retrieval_rate

    if empty_rate is not None:
        print(f"Empty retrieval rate: {empty_rate:.1%}")


def print_failures(report: EvaluationReport) -> None:

    print(f"\n--- Failures: {report.retriever_name} ---")

    failures = 0

    for result in report.answerable_results:

        metrics = result.metrics

        if metrics is None:
            continue

        issues: list[str] = []

        if metrics.recall < 1.0:
            issues.append("Incomplete retrieval")

        if metrics.reciprocal_rank < 1.0:
            issues.append("First relevant result ranked too low")

        if metrics.ndcg < 0.9999:
            issues.append("Suboptimal ranking")

        if not issues:
            continue

        failures += 1

        print(f"\nQuery: {result.query}")
        print(f"Category: {result.category}")
        print(f"Retrieved: {result.retrieved_ids}")
        print(f"Issues: {', '.join(issues)}")
        print(f"Recall: {metrics.recall:.4f}")
        print(f"RR:     {metrics.reciprocal_rank:.4f}")
        print(f"nDCG:   {metrics.ndcg:.4f}")

    if failures == 0:
        print("No retrieval or ranking failures.")


def warm_up_retrievers(
    strategies: list[tuple[str, Retriever]]
) -> None:

    warmup_queries = [
        "Software development",
        "Testing applications",
        "Artificial intelligence"
    ]

    print("\nWarming up retrieval strategies...")

    for name, retriever in strategies:

        for query in warmup_queries:
            retriever.retrieve(query, k=3)

        print(f"Ready: {name}")


def main() -> None:

    root = Path(__file__).resolve().parents[1]
    workspace = root / "assistant_workspace"

    # Initialize embedding provider

    provider = LocalEmbeddingProvider()

    # Initialize persistent vector store

    store = ChromaVectorStore(
        path=root / "data" / "chroma",
        model_id=provider.model_id,
        dimensions=provider.dimensions
    )

    # Initialize document ingestion

    ingestion = DocumentIngestionService(
        loader=DocumentLoader(),
        chunker=TextChunker(
            model_name=provider.model_id
        )
    )

    # Synchronize the knowledge base

    indexing = DocumentIndexingService(
        ingestion=ingestion,
        embedding_provider=provider,
        vector_store=store
    )

    indexing.synchronize(workspace)

    chunks = ingestion.ingest_directory(workspace)

    # Initialize semantic retrieval

    semantic = SemanticRetriever(
        embedding_provider=provider,
        vector_store=store
    )

    # Initialize keyword retrieval

    keyword = KeywordRetriever(chunks)

    # Initialize hybrid retrieval

    hybrid = HybridRetriever(
        semantic_retriever=semantic,
        keyword_retriever=keyword,
        rank_fusion=ReciprocalRankFusion(),
        candidate_k=20
    )

    # Initialize cross-encoder reranking

    reranked = RerankingRetriever(
        retriever=hybrid,
        reranker=CrossEncoderReranker(),
        candidate_k=20,
        min_score=None
    )

    # Load evaluation dataset

    dataset = build_rag_benchmark()

    # Register retrieval strategies

    strategies: list[tuple[str, Retriever]] = [
        ("Semantic Search", semantic),
        ("BM25 Keyword Search", keyword),
        ("Hybrid Search", hybrid),
        ("Hybrid + Cross-Encoder", reranked)
    ]

    # Print benchmark information

    print("\nRAG Retrieval Benchmark")
    print("=" * 50)
    print(f"Dataset: {dataset.name}")
    print(f"Indexed chunks: {store.count()}")
    print(f"Total queries: {len(dataset.samples)}")
    print(f"Answerable: {len(dataset.answerable_samples)}")
    print(f"Unanswerable: {len(dataset.unanswerable_samples)}")

    # Warm up all retrieval strategies

    warm_up_retrievers(strategies)

    # Execute benchmark

    print("\nStarting benchmark...")
    print("=" * 50)

    for name, retriever in strategies:

        evaluator = RetrievalEvaluator(
            retriever=retriever,
            retriever_name=name
        )

        report = evaluator.evaluate(
            dataset=dataset,
            k=3
        )

        print_report(report)
        print_failures(report)

    print("\n" + "=" * 50)
    print("Benchmark completed.")


if __name__ == "__main__":
    main()
