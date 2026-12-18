"""Query the dedicated sample index, with optional cloud query transformation."""
import argparse
import asyncio
from time import perf_counter
from pathlib import Path

from personal_ai_assistant.evaluation.sample_index import (
    DOCLING_INDEX, verify_sample_index, verify_index_contents,
)
from personal_ai_assistant.rag.query_transformation import QueryPlan, QueryStrategy, QueryTransformer
from personal_ai_assistant.rag.transformed_retriever import TransformedRetriever


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('query')
    parser.add_argument('--strategy', choices=[s.value for s in QueryStrategy], default='direct')
    parser.add_argument('--path', type=Path, default=DOCLING_INDEX)
    parser.add_argument('--allow-cloud-transformation', action='store_true',
                        help='Confirm the query may be sent to Anthropic for transformation')
    args = parser.parse_args()
    strategy = QueryStrategy(args.strategy)
    if strategy != QueryStrategy.DIRECT and not args.allow_cloud_transformation:
        parser.error('Non-direct strategies require --allow-cloud-transformation for authorized queries.')
    if not args.path.is_dir():
        parser.error('Index not found. Prepare the sample with scripts/index_sample_documents.py.')
    metadata = None
    if args.path.resolve() == DOCLING_INDEX.resolve():
        try:
            metadata = verify_sample_index()
        except ValueError as exc:
            parser.error(str(exc))

    from personal_ai_assistant.rag.chroma_vector_store import ChromaVectorStore
    from personal_ai_assistant.rag.local_embedding_provider import LocalEmbeddingProvider
    from personal_ai_assistant.rag.retriever import SemanticRetriever

    embedding = LocalEmbeddingProvider()
    store = ChromaVectorStore(path=args.path, model_id=embedding.model_id, dimensions=embedding.dimensions)
    if metadata is not None:
        verify_index_contents(store, metadata)
    if not store.count():
        raise RuntimeError('Index is empty; index documents first')
    dense = SemanticRetriever(embedding, store)
    start = perf_counter()
    if strategy == QueryStrategy.DIRECT:
        # No credentials, cloud client or LLM invocation for direct retrieval.
        query = args.query.strip()
        if not query:
            parser.error('Query must not be blank.')
        plan = QueryPlan(query, strategy, (query,))
        transformed = perf_counter()
        results = await asyncio.to_thread(dense.retrieve, query, 3)
    else:
        from anthropic import AsyncAnthropic
        from dotenv import load_dotenv
        from personal_ai_assistant.capstone.anthropic_provider import AnthropicProvider

        load_dotenv()
        async with AsyncAnthropic() as client:
            retriever = TransformedRetriever(dense, QueryTransformer(AnthropicProvider(client)), dense_retriever=dense)
            plan = await retriever.transformer.transform(args.query, strategy)
            transformed = perf_counter()
            results = await retriever.retrieve_plan(plan, k=3)
    ended = perf_counter()
    print('Effective strategy:', plan.strategy.value)
    print('Fallback:', plan.fallback, plan.fallback_reason or '')
    print('Queries:', plan.queries)
    if plan.hypothetical:
        print('Hypothetical document (not evidence):', plan.hypothetical)
    print(f'Transformation: {(transformed-start)*1000:.1f} ms; retrieval: {(ended-transformed)*1000:.1f} ms')
    for result in results:
        print(result.chunk.section, result.chunk.page, result.score, result.chunk.text[:300])


if __name__ == '__main__':
    asyncio.run(main())
