import asyncio
from unittest.mock import AsyncMock, Mock
import pytest
from personal_ai_assistant.rag.query_transformation import GeneratedHypotheticalDocument, GeneratedQueries, QueryStrategy, QueryTransformer
from personal_ai_assistant.rag.transformed_retriever import TransformedRetriever
from personal_ai_assistant.rag.document import DocumentChunk
from personal_ai_assistant.rag.vector_store import SearchResult


def test_direct_skips_provider():
    provider = AsyncMock()
    plan = asyncio.run(QueryTransformer(provider).transform(' question '))
    assert plan.queries == ('question',)
    provider.generate_structured.assert_not_called()


@pytest.mark.parametrize('strategy', [QueryStrategy.MULTI_QUERY, QueryStrategy.DECOMPOSITION])
def test_query_limits(strategy):
    provider = AsyncMock()
    provider.generate_structured.return_value = GeneratedQueries(queries=['QUESTION', ' ', 'a', ' A ', 'b', 'c'])
    plan = asyncio.run(QueryTransformer(provider).transform('question', strategy))
    assert plan.queries == ('question', 'a', 'b')


def test_failure_falls_back():
    provider = AsyncMock()
    provider.generate_structured.side_effect = RuntimeError('failure')
    plan = asyncio.run(QueryTransformer(provider).transform('question', QueryStrategy.REWRITE))
    assert plan.fallback and plan.strategy == QueryStrategy.DIRECT


def test_hyde_only_dense_and_fuses_real_chunks():
    provider = AsyncMock()
    provider.generate_structured.return_value = GeneratedHypotheticalDocument(document='A document parser detects table regions and extracts their cells. It then reconstructs rows and columns using the layout information from the source document.')
    chunk = DocumentChunk('id', 'doc', 'source', 'real evidence', 0, 2)
    base, dense = Mock(), Mock()
    base.retrieve.return_value = dense.retrieve.return_value = [SearchResult(chunk, 1.0)]
    retriever = TransformedRetriever(base, QueryTransformer(provider), dense_retriever=dense)
    result = asyncio.run(retriever.retrieve('question', strategy=QueryStrategy.HYDE))
    base.retrieve.assert_called_once_with('question', 20)
    dense.retrieve.assert_called_once_with('A document parser detects table regions and extracts their cells. It then reconstructs rows and columns using the layout information from the source document.', 20)
    assert len(result) == 1 and result[0].chunk == chunk


def test_hyde_requires_dense():
    retriever = TransformedRetriever(Mock(), QueryTransformer(AsyncMock()))
    with pytest.raises(ValueError):
        asyncio.run(retriever.retrieve('question', strategy=QueryStrategy.HYDE))


def test_schema_compatibility():
    schema = GeneratedQueries.model_json_schema()
    assert schema['additionalProperties'] is False
    assert 'maxItems' not in schema['properties']['queries']
    with pytest.raises(ValueError):
        GeneratedQueries(queries=['x'] * 9)


def test_hyde_rejects_keywords():
    provider = AsyncMock()
    provider.generate_structured.return_value = GeneratedHypotheticalDocument(document='table recognition PDF')
    plan = asyncio.run(QueryTransformer(provider).transform('question', QueryStrategy.HYDE))
    assert plan.fallback_reason == 'invalid_hypothetical'


def test_fallback_logging_is_private(caplog):
    provider = AsyncMock()
    provider.generate_structured.side_effect = RuntimeError('secret exception text')
    plan = asyncio.run(QueryTransformer(provider).transform('secret query', QueryStrategy.REWRITE))
    assert plan.fallback_reason == 'provider_or_validation_error'
    assert 'RuntimeError' in caplog.text
    assert 'secret' not in caplog.text


def test_duplicate_fallback_reason():
    provider = AsyncMock()
    provider.generate_structured.return_value = GeneratedQueries(queries=['QUESTION'])
    plan = asyncio.run(QueryTransformer(provider).transform('question', QueryStrategy.REWRITE))
    assert plan.fallback_reason == 'no_usable_transformation'


def test_retrieve_plan_does_not_call_provider():
    provider = AsyncMock()
    base = Mock()
    base.retrieve.return_value = []
    transformer = QueryTransformer(provider)
    plan = asyncio.run(transformer.transform('question'))
    retriever = TransformedRetriever(base, transformer)
    assert asyncio.run(retriever.retrieve_plan(plan)) == []
    provider.generate_structured.assert_not_called()


def test_hyde_uses_dedicated_schema():
    provider = AsyncMock()
    passage = 'A parser detects table regions and extracts their cells. It reconstructs rows and columns using spatial relationships in the source document.'
    provider.generate_structured.return_value = GeneratedHypotheticalDocument(document=passage)
    plan = asyncio.run(QueryTransformer(provider).transform('question', QueryStrategy.HYDE))
    assert plan.hypothetical == passage and not plan.fallback
    assert provider.generate_structured.call_args.args[1] is GeneratedHypotheticalDocument
    schema = GeneratedHypotheticalDocument.model_json_schema()
    assert schema['additionalProperties'] is False
    assert schema['properties']['document']['type'] == 'string'
    assert set(schema['properties']) == {'document'}


def test_hyde_rejects_oversized_passage():
    provider = AsyncMock()
    provider.generate_structured.return_value = GeneratedHypotheticalDocument(document='A complete sentence with several words. ' * 30)
    plan = asyncio.run(QueryTransformer(provider).transform('question', QueryStrategy.HYDE))
    assert plan.fallback_reason == 'invalid_hypothetical'
