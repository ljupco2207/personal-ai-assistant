"""End-to-end advanced RAG demo over one authorized public PDF."""
import argparse
import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from anthropic import AsyncAnthropic
from dotenv import load_dotenv

from personal_ai_assistant.capstone.anthropic_provider import AnthropicProvider
from personal_ai_assistant.capstone.exceptions import ProviderError
from personal_ai_assistant.integrations.docling.chunking import DoclingChunker
from personal_ai_assistant.rag.adaptive_query_router import AdaptiveQueryRouter
from personal_ai_assistant.rag.chroma_vector_store import ChromaVectorStore
from personal_ai_assistant.rag.context_builder import ContextBuilder
from personal_ai_assistant.rag.corrective_retriever import CorrectiveRetriever
from personal_ai_assistant.rag.document_loader import DocumentLoader
from personal_ai_assistant.rag.evidence_evaluator import EvidenceEvaluator
from personal_ai_assistant.rag.local_embedding_provider import LocalEmbeddingProvider
from personal_ai_assistant.rag.parent_child_chunker import build_parent_groups
from personal_ai_assistant.rag.parent_child_retriever import ParentChildRetriever
from personal_ai_assistant.rag.parent_document_store import SQLiteParentDocumentStore
from personal_ai_assistant.rag.query_transformation import QueryStrategy, QueryTransformer
from personal_ai_assistant.rag.rag_prompt_builder import RAGPromptBuilder
from personal_ai_assistant.rag.rag_service import RAGService
from personal_ai_assistant.rag.retriever import SemanticRetriever
from personal_ai_assistant.rag.transformed_retriever import TransformedRetriever


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('document', type=Path)
    parser.add_argument('query')
    parser.add_argument('--strategy', choices=[s.value for s in QueryStrategy])
    parser.add_argument('--max-corrections', type=int, choices=[0, 1, 2], default=2)
    parser.add_argument('--allow-cloud-evaluation', action='store_true',
                        help='Confirm this document and query are authorized for Anthropic evaluation and generation.')
    args = parser.parse_args()
    if not args.allow_cloud_evaluation:
        parser.error('Explicit cloud authorization is required for this demo.')
    if not args.document.is_file() or args.document.suffix.lower() != '.pdf':
        parser.error('Supply a local public PDF file.')
    load_dotenv()

    # Fresh isolated corpus: never modify the existing vector or parent index.
    doc, document_id = DocumentLoader(advanced=True).load_structured(args.document)
    children = DoclingChunker('hybrid', max_tokens=200).chunk(
        doc, document_id, str(args.document.resolve()))
    parents = build_parent_groups(children)
    embedding = LocalEmbeddingProvider()

    with TemporaryDirectory() as directory:
        path = Path(directory)
        store = ChromaVectorStore(path=path / 'chroma', model_id=embedding.model_id,
                                  dimensions=embedding.dimensions)
        store.upsert(children, embedding.embed([c.embedding_text or c.text for c in children]))
        parent_store = SQLiteParentDocumentStore(path / 'parents.db')
        parent_store.replace_all(parents)
        dense = SemanticRetriever(embedding, store)
        expanded = ParentChildRetriever(dense, parent_store)
        print(f'Indexed children: {len(children)} | parents: {len(parents)}')

        async with AsyncAnthropic() as client:
            provider = AnthropicProvider(client)
            transformed = TransformedRetriever(expanded, QueryTransformer(provider),
                                                dense_retriever=expanded)
            corrective = CorrectiveRetriever(AdaptiveQueryRouter(provider), transformed,
                                             EvidenceEvaluator(provider),
                                             max_corrections=args.max_corrections)
            service = RAGService(client, expanded, ContextBuilder(), RAGPromptBuilder(),
                                 transformed_retriever=transformed, corrective_retriever=corrective)
            start = perf_counter()
            try:
                result = await service.answer(args.query, corrective=True,
                            strategy=QueryStrategy(args.strategy) if args.strategy else None)
            except ProviderError:
                raise SystemExit('Answer rejected: incomplete generation or invalid source citations.') from None
            for attempt in result.retrieval_attempts:
                print(f'Round {attempt.number}: {attempt.strategy.value} | '
                      f'{attempt.search_count} searches | {attempt.evidence_count} sources | '
                      f'{attempt.source_tokens} source tokens | {attempt.status.value} | '
                      f'{attempt.duration_ms:.1f} ms')
            print('Evidence assessment:', result.evidence_status.value if result.evidence_status else '-')
            print('Stop reason:', result.retrieval_stop_reason)
            print(f'Question-to-answer time: {(perf_counter() - start) * 1000:.1f} ms')
            print('\n--- ANSWER ---')
            print(result.answer)
            print('\n--- CITED SOURCES ---')
            for source in result.cited_sources:
                print(f'[Source {source.source_id}] {Path(source.source).name} | page {source.page}')
            print('Answer-generation tokens:', result.total_tokens)


if __name__ == '__main__':
    asyncio.run(main())
