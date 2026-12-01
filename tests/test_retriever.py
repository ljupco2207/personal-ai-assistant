
from unittest.mock import Mock

import pytest

from personal_ai_assistant.rag.document import DocumentChunk
from personal_ai_assistant.rag.embedding_provider import (
    EmbeddingProvider,
)
from personal_ai_assistant.rag.vector_store import (
    VectorStore,
    SearchResult,
)
from personal_ai_assistant.rag.retriever import (
    SemanticRetriever,
)


def make_result(score: float) -> SearchResult:
    return SearchResult(
        chunk=DocumentChunk(
            chunk_id=f"chunk-{score}",
            document_id="doc-1",
            source="document.md",
            text="Example content",
            chunk_index=0,
            token_count=2
        ),
        score=score
    )


@pytest.fixture
def dependencies():
    provider = Mock(spec=EmbeddingProvider)
    store = Mock(spec=VectorStore)

    provider.embed.return_value = [[1.0, 0.0]]
    store.search.return_value = [
        make_result(0.8),
        make_result(0.4),
        make_result(0.1)
    ]

    return provider, store


def test_retrieve(dependencies):
    provider, store = dependencies

    retriever = SemanticRetriever(provider, store)

    results = retriever.retrieve("Swift actors", k=3)

    provider.embed.assert_called_once_with(
        ["Swift actors"]
    )

    store.search.assert_called_once_with(
        query_embedding=[1.0, 0.0],
        k=3
    )

    assert len(results) == 3


def test_query_is_trimmed(dependencies):
    provider, store = dependencies

    retriever = SemanticRetriever(provider, store)

    retriever.retrieve("  Swift  ")

    provider.embed.assert_called_once_with(["Swift"])


def test_minimum_score_filtering(dependencies):
    provider, store = dependencies

    retriever = SemanticRetriever(
        provider,
        store,
        min_score=0.4
    )

    results = retriever.retrieve("Swift")

    assert [r.score for r in results] == [0.8, 0.4]


def test_all_results_filtered(dependencies):
    provider, store = dependencies

    retriever = SemanticRetriever(
        provider,
        store,
        min_score=0.9
    )

    assert retriever.retrieve("Swift") == []


def test_empty_query(dependencies):
    provider, store = dependencies

    retriever = SemanticRetriever(provider, store)

    with pytest.raises(ValueError):
        retriever.retrieve("   ")

    provider.embed.assert_not_called()


def test_invalid_k(dependencies):
    provider, store = dependencies

    retriever = SemanticRetriever(provider, store)

    with pytest.raises(ValueError):
        retriever.retrieve("Swift", k=0)


def test_invalid_minimum_score(dependencies):
    provider, store = dependencies

    with pytest.raises(ValueError):
        SemanticRetriever(
            provider,
            store,
            min_score=1.5
        )


def test_non_finite_minimum_score(dependencies):
    provider, store = dependencies

    with pytest.raises(ValueError):
        SemanticRetriever(
            provider,
            store,
            min_score=float("nan")
        )
