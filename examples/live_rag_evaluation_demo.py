
import asyncio
import os
from pathlib import Path

from anthropic import AsyncAnthropic
from dotenv import load_dotenv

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
from personal_ai_assistant.rag.context_builder import (
    ContextBuilder,
)
from personal_ai_assistant.rag.rag_prompt_builder import (
    RAGPromptBuilder,
)
from personal_ai_assistant.rag.rag_service import (
    RAGService,
)
from personal_ai_assistant.evaluation.generation_judge import (
    LLMGenerationJudge,
)
from personal_ai_assistant.evaluation.generation_evaluator import (
    GenerationEvaluator,
)
from personal_ai_assistant.evaluation.live_rag_evaluator import (
    LiveRAGEvaluator,
)
from personal_ai_assistant.evaluation.generation_benchmark import (
    build_generation_benchmark,
)
from personal_ai_assistant.evaluation.generation_report import (
    GenerationEvaluationReport,
)


def format_score(score: float | None) -> str:

    return "N/A" if score is None else f"{score:.2%}"


def print_report(
    report: GenerationEvaluationReport,
) -> None:

    print("\n" + "=" * 60)
    print("GENERATION EVALUATION REPORT")
    print("=" * 60)

    print(f"Dataset: {report.dataset_name}")
    print(f"Total queries: {report.total_queries}")

    print("\nQuality metrics")

    metrics = {
        "Faithfulness": report.average_faithfulness,
        "Correctness": report.average_correctness,
        "Relevance": report.average_relevance,
        "Completeness": report.average_completeness,
        "Citation support": report.average_citation_support,
        "Citation validity": report.average_citation_validity,
        "Citation rate": report.citation_rate,
        "Abstention accuracy": report.abstention_accuracy,
    }

    for name, score in metrics.items():
        print(f"{name}: {format_score(score)}")

    print("\nAssistant token consumption")

    print(f"Input tokens: {report.total_input_tokens}")
    print(f"Output tokens: {report.total_output_tokens}")
    print(f"Total tokens: {report.total_tokens}")
    print(f"Average tokens: {report.average_tokens:.2f}")

    print("\nAssistant performance")

    print(
        f"Average latency: "
        f"{report.average_latency_ms:.2f} ms"
    )

    print(
        f"Maximum latency: "
        f"{report.max_latency_ms:.2f} ms"
    )

    print("\nPotential failures")

    failures = 0

    for result in report.results:

        judge = result.judge

        low_scores = []

        for name in (
            "faithfulness",
            "correctness",
            "completeness",
            "citation_support",
        ):

            metric = getattr(judge, name)

            if metric is not None and metric.score < 0.8:

                low_scores.append(
                    f"{name}={metric.score:.2f}"
                )

        if result.deterministic.invalid_source_ids:

            low_scores.append(
                "Invalid citations: "
                f"{result.deterministic.invalid_source_ids}"
            )

        if not result.correct_abstention:
            low_scores.append("Incorrect abstention")

        if low_scores:

            failures += 1

            print(f"\nQuery: {result.query}")

            for issue in low_scores:
                print(f"  - {issue}")

    if failures == 0:
        print("No failures detected by the configured checks.")

    print(f"\nTotal flagged queries: {failures}")


async def main() -> None:

    root = Path(__file__).resolve().parents[1]

    load_dotenv(root / ".env")

    api_key = os.getenv("ANTHROPIC_API_KEY")

    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is missing")

    workspace = root / "assistant_workspace"

    print("Initializing RAG evaluation...")

    provider = LocalEmbeddingProvider()

    store = ChromaVectorStore(
        path=root / "data" / "chroma",
        model_id=provider.model_id,
        dimensions=provider.dimensions,
    )

    ingestion = DocumentIngestionService(
        loader=DocumentLoader(),
        chunker=TextChunker(
            model_name=provider.model_id,
        ),
    )

    indexing = DocumentIndexingService(
        ingestion=ingestion,
        embedding_provider=provider,
        vector_store=store,
    )

    indexing.synchronize(workspace)

    chunks = ingestion.ingest_directory(workspace)

    semantic = SemanticRetriever(
        embedding_provider=provider,
        vector_store=store,
    )

    keyword = KeywordRetriever(chunks)

    hybrid = HybridRetriever(
        semantic_retriever=semantic,
        keyword_retriever=keyword,
        rank_fusion=ReciprocalRankFusion(),
        candidate_k=20,
    )

    dataset = build_generation_benchmark()

    print(f"Indexed chunks: {store.count()}")
    print(f"Benchmark queries: {len(dataset.samples)}")

    # Warm up local retrieval.
    hybrid.retrieve("Software development", k=3)

    async with AsyncAnthropic(
        api_key=api_key,
    ) as client:

        rag_service = RAGService(
            client=client,
            retriever=hybrid,
            context_builder=ContextBuilder(),
            prompt_builder=RAGPromptBuilder(),
        )

        judge = LLMGenerationJudge(client=client)

        generation_evaluator = GenerationEvaluator(
            judge=judge,
        )

        live_evaluator = LiveRAGEvaluator(
            rag_service=rag_service,
            generation_evaluator=generation_evaluator,
        )

        results = []

        for index, sample in enumerate(
            dataset.samples,
            start=1,
        ):

            print(
                f"\n[{index}/{len(dataset.samples)}] "
                f"{sample.query}"
            )

            result = await live_evaluator.evaluate(
                sample=sample,
                k=3,
            )

            results.append(result)

            print(
                "Faithfulness: "
                f"{format_score(result.judge.faithfulness.score) if result.judge.faithfulness else 'N/A'}"
            )

            print(
                "Correctness: "
                f"{format_score(result.judge.correctness.score) if result.judge.correctness else 'N/A'}"
            )

            print(f"Abstained: {result.judge.abstained}")

            print(
                f"Tokens: "
                f"{result.deterministic.total_tokens}"
            )

            print(
                f"Latency: "
                f"{result.deterministic.latency_ms:.2f} ms"
            )

        report = GenerationEvaluationReport(
            dataset_name=dataset.name,
            results=tuple(results),
        )

        print_report(report)


if __name__ == "__main__":
    asyncio.run(main())
