"""Run corrective retrieval over the public Docling report's existing index."""
import argparse
import asyncio
from pathlib import Path
from time import perf_counter

from personal_ai_assistant.evaluation.sample_index import (
    DOCLING_INDEX, verify_sample_index, verify_index_contents,
)
from personal_ai_assistant.rag.query_transformation import QueryStrategy



async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('query')
    parser.add_argument('--path', type=Path, default=DOCLING_INDEX)
    parser.add_argument('--strategy', choices=[s.value for s in QueryStrategy])
    parser.add_argument('--max-corrections', type=int, choices=[0, 1, 2], default=2)
    parser.add_argument('--allow-cloud-evaluation', action='store_true',
                        help='Confirm the indexed source passages and query may be sent to Anthropic.')
    args = parser.parse_args()
    if not args.allow_cloud_evaluation:
        parser.error('Use --allow-cloud-evaluation only for authorized source data.')
    if not args.path.is_dir():
        parser.error('Index directory not found. Run scripts/index_sample_documents.py first.')
    metadata = None
    if args.path.resolve() == DOCLING_INDEX.resolve():
        try:
            metadata = verify_sample_index()
        except ValueError as exc:
            parser.error(str(exc))
    from anthropic import AsyncAnthropic
    from dotenv import load_dotenv
    from personal_ai_assistant.capstone.anthropic_provider import AnthropicProvider
    from personal_ai_assistant.rag.adaptive_query_router import AdaptiveQueryRouter
    from personal_ai_assistant.rag.chroma_vector_store import ChromaVectorStore
    from personal_ai_assistant.rag.corrective_retriever import CorrectiveRetriever
    from personal_ai_assistant.rag.evidence_evaluator import EvidenceEvaluator
    from personal_ai_assistant.rag.local_embedding_provider import LocalEmbeddingProvider
    from personal_ai_assistant.rag.query_transformation import QueryTransformer
    from personal_ai_assistant.rag.retriever import SemanticRetriever
    from personal_ai_assistant.rag.transformed_retriever import TransformedRetriever

    load_dotenv()
    embedding = LocalEmbeddingProvider()
    store = ChromaVectorStore(path=args.path, model_id=embedding.model_id,
                              dimensions=embedding.dimensions)
    if metadata is not None:
        verify_index_contents(store, metadata)
    if not store.count():
        raise RuntimeError('Index is empty; index documents first')
    dense = SemanticRetriever(embedding, store)
    async with AsyncAnthropic() as client:
        provider = AnthropicProvider(client)
        transformed = TransformedRetriever(dense, QueryTransformer(provider), dense_retriever=dense)
        corrective = CorrectiveRetriever(AdaptiveQueryRouter(provider), transformed,
                                         EvidenceEvaluator(provider), max_corrections=args.max_corrections)
        start = perf_counter()
        result = await corrective.retrieve(args.query,
                    strategy=QueryStrategy(args.strategy) if args.strategy else None)
        for attempt in result.attempts:
            print(f'Round {attempt.number}: {attempt.strategy.value} | '
                  f'{attempt.search_count} searches | {attempt.evidence_count} sources | '
                  f'{attempt.source_tokens} source tokens | {attempt.status.value} | '
                  f'{attempt.duration_ms:.1f} ms')
        print('Final assessment:', result.assessment.status.value)
        print('Stop reason:', result.stop_reason)
        print(f'Total time: {(perf_counter() - start) * 1000:.1f} ms')
        if not result.is_sufficient:
            print('ABSTAIN: no sufficient evidence to answer the question.')
        else:
            print('Accepted evidence:')
            for match in result.results:
                chunk = match.chunk
                print(f'Page {chunk.page} | {chunk.section} | {chunk.text[:300]}')


if __name__ == '__main__':
    asyncio.run(main())
