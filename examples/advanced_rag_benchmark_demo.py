"""Compare advanced retrieval on the public Docling Technical Report."""
import argparse
import asyncio
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from personal_ai_assistant.evaluation.advanced_retrieval_evaluator import (
    AdvancedRetrievalEvaluator, RetrievalOutcome, CORRECTIVE_FAILURE_REASONS,
)
from personal_ai_assistant.evaluation.benchmark_usage import UsageCountingClient
from personal_ai_assistant.evaluation.docling_benchmark import build_docling_benchmark
from personal_ai_assistant.rag.adaptive_query_router import AdaptiveQueryRouter
from personal_ai_assistant.rag.context_builder import ContextBuilder
from personal_ai_assistant.rag.corrective_retriever import CorrectiveRetriever
from personal_ai_assistant.rag.evidence_evaluator import EvidenceEvaluator
from personal_ai_assistant.rag.query_transformation import QueryStrategy, QueryTransformer
from personal_ai_assistant.rag.transformed_retriever import TransformedRetriever


def fmt(value):
    return 'N/A' if value is None else f'{value:.3f}'


def fit_context(hits, k, context_builder):
    # Retrieval APIs normally return unique chunk IDs. Defensively deduplicate
    # them before building context, preserving the first raw hit.
    unique = {}
    for result in hits[:k]:
        unique.setdefault(result.chunk.chunk_id, result)
    context = context_builder.build(list(unique.values()))
    return tuple(unique[source.chunk_id] for source in context.sources)


def local_configuration(retriever, context_builder):
    async def run(query, k):
        # Both retrieval-only and gated configurations use the same final
        # formatted context budget. Score only chunks that fit that budget.
        hits = await asyncio.to_thread(retriever.retrieve, query, k)
        return RetrievalOutcome(fit_context(hits, k, context_builder))
    return run


def transformed_configuration(retriever, context_builder, router=None):
    async def run(query, k):
        strategy = (await router.route(query)).strategy if router else QueryStrategy.MULTI_QUERY
        plan = await retriever.transformer.transform(query, strategy)
        hits = await retriever.retrieve_plan(plan, k)
        # Count transformed query operations, not inner dense/BM25 calls.
        searches = 1 if plan.strategy == QueryStrategy.DIRECT else len(plan.queries) + int(plan.hypothetical is not None)
        return RetrievalOutcome(fit_context(hits, k, context_builder),
                                stop_reason=plan.fallback_reason, searches=searches, rounds=1)
    return run


def corrective_configuration(retriever, context_builder):
    async def run(query, k):
        result = await retriever.retrieve(query, k, context_builder=context_builder)
        failed = result.stop_reason in CORRECTIVE_FAILURE_REASONS
        return RetrievalOutcome(result.results, result.is_sufficient, result.stop_reason,
                                len(result.attempts), sum(a.search_count for a in result.attempts), failed)
    return run


async def retrieval_benchmarks(configurations, benchmark, document_id, k, metered=None):
    rows = []
    print('\nConfiguration | P@K | R@K | MRR | NDCG | p50 ms | p95 ms | Gate accuracy | Failures')
    for name, retrieve in configurations:
        before = metered.snapshot() if metered else None
        report = await AdvancedRetrievalEvaluator(name, retrieve, document_id=document_id).evaluate(benchmark, k)
        usage = asdict(metered.snapshot().since(before)) if metered else None
        metrics = report.average_metrics
        print(f'{name} | {fmt(metrics.precision if metrics else None)} | '
              f'{fmt(metrics.recall if metrics else None)} | {fmt(metrics.reciprocal_rank if metrics else None)} | '
              f'{fmt(metrics.ndcg if metrics else None)} | {report.p50_latency_ms:.1f} | '
              f'{report.p95_latency_ms:.1f} | {fmt(report.gate_accuracy)} | {report.failed_queries}')
        if usage and usage['calls_started']:
            print('  SDK usage:', usage)
        rows.append({
            'configuration': name, 'k': k, 'query_count': report.total_queries,
            'answerable_count': len(report.answerable_results),
            'metrics': asdict(metrics) if metrics else None,
            'latency_ms': {'mean': report.average_latency_ms, 'p50': report.p50_latency_ms,
                           'p95': report.p95_latency_ms, 'p99': report.p99_latency_ms},
            'mean_source_tokens': report.average_source_tokens,
            'unanswerable_empty_result_rate': report.empty_retrieval_rate,
            'gate_accuracy': report.gate_accuracy, 'false_abstentions': report.false_abstentions,
            'false_acceptances': report.false_acceptances, 'failures': report.failed_queries,
            'llm_usage': usage,
            'cases': [asdict(r) for r in report.results],
        })
    return rows


async def generation_benchmarks(services, benchmark, k, metered):
    # Reuse the existing answer-quality judge and aggregations.
    from personal_ai_assistant.evaluation.generation_evaluator import GenerationEvaluator
    from personal_ai_assistant.evaluation.generation_judge import LLMGenerationJudge
    from personal_ai_assistant.evaluation.generation_report import GenerationEvaluationReport
    from personal_ai_assistant.evaluation.live_rag_evaluator import LiveRAGEvaluator

    judge = GenerationEvaluator(LLMGenerationJudge(metered))
    rows = []
    print('\nConfiguration | Faithfulness | Correctness | Relevance | Completeness | Citation support | Abstention | Mean ms | Failures')
    for name, service, corrective in services:
        before = metered.snapshot()
        evaluator = LiveRAGEvaluator(service, judge)
        results, failures = [], []
        for sample in benchmark.dataset.samples:
            try:
                results.append(await evaluator.evaluate(sample, k=k, corrective=corrective))
            except Exception as error:
                # Never count rejected or failed generation as a successful answer
                # or a correct abstention. Make the omitted cases explicit.
                failures.append({'query': sample.query, 'error_type': type(error).__name__})
        report = GenerationEvaluationReport(benchmark.name, tuple(results))
        usage = asdict(metered.snapshot().since(before))
        metrics = {
            'faithfulness': report.average_faithfulness, 'correctness': report.average_correctness,
            'relevance': report.average_relevance, 'completeness': report.average_completeness,
            'citation_support': report.average_citation_support, 'citation_validity': report.average_citation_validity,
            'citation_rate': report.citation_rate, 'abstention_accuracy': report.abstention_accuracy,
        }
        score = sum(r.correct_abstention for r in results) / len(benchmark.cases)
        print(f'{name} | {fmt(metrics["faithfulness"])} | {fmt(metrics["correctness"])} | '
              f'{fmt(metrics["relevance"])} | {fmt(metrics["completeness"])} | '
              f'{fmt(metrics["citation_support"])} | {fmt(score)} | '
              f'{fmt(report.average_latency_ms if results else None)} | {len(failures)}')
        print('  SDK usage:', usage, '| answer-generation tokens:', report.total_tokens)
        rows.append({
            'configuration': name, 'k': k, 'query_count': len(benchmark.cases),
            'scored_count': report.total_queries, 'failures': failures,
            'metrics_scored_cases_only': metrics,
            'abstention_accuracy_all_cases': score,
            'mean_question_to_answer_ms_scored_cases_only': report.average_latency_ms if results else None,
            'answer_generation_tokens_scored_cases_only': report.total_tokens,
            'llm_usage': usage,
            'cases': [{'query': r.query, 'correct_abstention': r.correct_abstention,
                       'deterministic': asdict(r.deterministic), 'judge': r.judge.model_dump(mode='json')}
                      for r in results],
        })
    return rows


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('document', type=Path)
    parser.add_argument('--mode', choices=['retrieval', 'generation'], default='retrieval')
    parser.add_argument('--k', type=int, choices=range(1, 11), default=5)
    parser.add_argument('--limit', type=int, choices=range(1, 16),
                        help='Limit dataset cases (default: 15 local, 5 cloud-enabled).')
    parser.add_argument('--allow-cloud-evaluation', action='store_true',
                        help='Permit sending the public corpus and questions to Anthropic.')
    parser.add_argument('--max-corrections', type=int, choices=[0, 1, 2], default=2)
    parser.add_argument('--output', type=Path, help='Optional JSON report file.')
    args = parser.parse_args()
    if args.mode == 'generation' and not args.allow_cloud_evaluation:
        parser.error('Generation evaluation requires explicit cloud authorization.')
    if not args.document.is_file() or args.document.suffix.lower() != '.pdf':
        parser.error('Provide the local Docling Technical Report PDF (arXiv:2408.09869v5).')

    # Heavy and cloud SDK imports are delayed until after argument validation.
    from personal_ai_assistant.integrations.docling.chunking import DoclingChunker
    from personal_ai_assistant.rag.chroma_vector_store import ChromaVectorStore
    from personal_ai_assistant.rag.document_loader import DocumentLoader
    from personal_ai_assistant.rag.hybrid_retriever import HybridRetriever
    from personal_ai_assistant.rag.keyword_retriever import KeywordRetriever
    from personal_ai_assistant.rag.local_embedding_provider import LocalEmbeddingProvider
    from personal_ai_assistant.rag.parent_child_chunker import build_parent_groups
    from personal_ai_assistant.rag.parent_child_retriever import ParentChildRetriever
    from personal_ai_assistant.rag.parent_document_store import SQLiteParentDocumentStore
    from personal_ai_assistant.rag.rank_fusion import ReciprocalRankFusion
    from personal_ai_assistant.rag.retriever import SemanticRetriever

    full_benchmark = build_docling_benchmark()
    benchmark = full_benchmark.limited(args.limit or (5 if args.allow_cloud_evaluation else None))
    doc, document_id = DocumentLoader(advanced=True).load_structured(args.document)
    children = DoclingChunker('hybrid', max_tokens=200).chunk(doc, document_id, str(args.document.resolve()))
    groups = build_parent_groups(children)
    if not children or not any('tableformer' in c.text.casefold() for c in children):
        parser.error('Expected the Docling Technical Report corpus; verify the PDF.')
    # Missing passages remain in the ground truth: extraction failures should
    # reduce scores rather than silently making the benchmark easier.
    missing = benchmark.missing_labels(children, document_id)
    if missing:
        print('Warning: some labeled evidence was not found in child chunks:', missing)
    if benchmark.dataset.answerable_samples and all(
            len(missing.get(c.query, ())) == len(c.labels) for c in benchmark.cases if c.labels):
        # A different PDF or incompatible extraction would make comparison misleading.
        parser.error('No benchmark labels match the extracted document.')
    embedding = LocalEmbeddingProvider()
    context_builder = ContextBuilder()
    sha256 = hashlib.sha256(args.document.read_bytes()).hexdigest()

    with TemporaryDirectory() as directory:
        path = Path(directory)
        store = ChromaVectorStore(path=path / 'chroma', model_id=embedding.model_id, dimensions=embedding.dimensions)
        store.upsert(children, embedding.embed([c.embedding_text or c.text for c in children]))
        parents = SQLiteParentDocumentStore(path / 'parents.db')
        parents.replace_all(groups)
        dense = SemanticRetriever(embedding, store)
        keyword = KeywordRetriever(children)
        hybrid = HybridRetriever(dense, keyword, ReciprocalRankFusion())
        parent_hybrid = ParentChildRetriever(hybrid, parents)
        parent_dense = ParentChildRetriever(dense, parents)
        # Warm up each local path once outside measurement.
        for local in (dense, keyword, hybrid, parent_hybrid, parent_dense):
            local.retrieve('document processing', args.k)
        print(f'Cases: {len(benchmark.cases)} | children: {len(children)} | parents: {len(groups)} | k: {args.k}')
        print('Metrics use one page+anchor evidence unit per rank; duplicate units do not earn extra credit.')
        configurations = [(name, local_configuration(retriever, context_builder)) for name, retriever in (
            ('dense', dense), ('keyword_bm25', keyword), ('hybrid_rrf', hybrid), ('parent_child_hybrid', parent_hybrid))]
        if not args.allow_cloud_evaluation:
            rows = await retrieval_benchmarks(configurations, benchmark, document_id, args.k)
        else:
            from anthropic import AsyncAnthropic
            from dotenv import load_dotenv
            from personal_ai_assistant.capstone.anthropic_provider import AnthropicProvider
            from personal_ai_assistant.rag.rag_prompt_builder import RAGPromptBuilder
            from personal_ai_assistant.rag.rag_service import RAGService

            load_dotenv()
            async with AsyncAnthropic(max_retries=0) as client:
                metered = UsageCountingClient(client)
                provider = AnthropicProvider(metered)
                transformed = TransformedRetriever(parent_hybrid, QueryTransformer(provider),
                                                    dense_retriever=parent_dense)
                router = AdaptiveQueryRouter(provider)
                corrective = CorrectiveRetriever(router, transformed, EvidenceEvaluator(provider),
                                                 max_corrections=args.max_corrections)
                if args.mode == 'retrieval':
                    configurations.extend((
                        ('parent_multi_query', transformed_configuration(transformed, context_builder)),
                        ('parent_adaptive', transformed_configuration(transformed, context_builder, router)),
                        ('parent_corrective', corrective_configuration(corrective, context_builder)),
                    ))
                    rows = await retrieval_benchmarks(configurations, benchmark, document_id, args.k, metered)
                else:
                    direct = RAGService(metered, dense, context_builder, RAGPromptBuilder())
                    advanced = RAGService(metered, parent_hybrid, context_builder, RAGPromptBuilder(),
                                          transformed_retriever=transformed, corrective_retriever=corrective)
                    rows = await generation_benchmarks((('direct', direct, False),
                                                         ('advanced_corrective', advanced, True)),
                                                        benchmark, args.k, metered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({
            'dataset': benchmark.name, 'document_sha256': sha256, 'embedding_model': embedding.model_id,
            'mode': args.mode, 'max_corrections': args.max_corrections,
            'missing_child_labels': missing, 'results': rows,
        }, indent=2, ensure_ascii=False), encoding='utf-8')
        print('Report saved:', args.output)


if __name__ == '__main__':
    asyncio.run(main())
