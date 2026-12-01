
from pathlib import Path

import pytest

from personal_ai_assistant.rag.chroma_vector_store import (
    ChromaVectorStore,
)
from personal_ai_assistant.rag.document import DocumentChunk


@pytest.fixture
def store(tmp_path: Path) -> ChromaVectorStore:
    return ChromaVectorStore(
        path=tmp_path / "chroma",
        model_id="test-model",
        dimensions=3
    )


def make_chunk(
    chunk_id: str = "chunk-1",
    document_id: str = "doc-1",
    text: str = "Swift concurrency",
    page: int | None = None
) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        document_id=document_id,
        source=f"{document_id}.md",
        text=text,
        chunk_index=0,
        token_count=2,
        page=page
    )


def test_empty_store(store):
    assert store.count() == 0
    assert store.get_chunk_ids() == set()


def test_upsert_chunk(store):
    store.upsert(
        [make_chunk()],
        [[1.0, 0.0, 0.0]]
    )

    assert store.count() == 1
    assert store.get_chunk_ids() == {"chunk-1"}


def test_upsert_does_not_duplicate(store):
    chunk = make_chunk()

    store.upsert([chunk], [[1.0, 0.0, 0.0]])
    store.upsert([chunk], [[1.0, 0.0, 0.0]])

    assert store.count() == 1


def test_upsert_updates_existing_chunk(store):
    store.upsert(
        [make_chunk()],
        [[1.0, 0.0, 0.0]]
    )

    updated = make_chunk(text="Updated content")

    store.upsert(
        [updated],
        [[0.0, 1.0, 0.0]]
    )

    results = store.search([0.0, 1.0, 0.0])

    assert store.count() == 1
    assert results[0].chunk.text == "Updated content"


def test_search_ranks_by_similarity(store):
    chunks = [
        make_chunk(chunk_id="swift"),
        make_chunk(chunk_id="python")
    ]

    store.upsert(
        chunks,
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0]
        ]
    )

    results = store.search(
        [1.0, 0.0, 0.0],
        k=2
    )

    assert results[0].chunk.chunk_id == "swift"
    assert results[0].score == pytest.approx(1.0)
    assert results[1].score == pytest.approx(0.0)


def test_search_empty_store(store):
    assert store.search([1.0, 0.0, 0.0]) == []


def test_search_preserves_metadata(store):
    chunk = make_chunk(page=7)

    store.upsert(
        [chunk],
        [[1.0, 0.0, 0.0]]
    )

    results = store.search([1.0, 0.0, 0.0])

    assert results[0].chunk == chunk


def test_search_preserves_none_page(store):
    chunk = make_chunk(page=None)

    store.upsert(
        [chunk],
        [[1.0, 0.0, 0.0]]
    )

    results = store.search([1.0, 0.0, 0.0])

    assert results[0].chunk.page is None


def test_metadata_filtering(store):
    chunks = [
        make_chunk("chunk-1", "doc-1"),
        make_chunk("chunk-2", "doc-2")
    ]

    store.upsert(
        chunks,
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0]
        ]
    )

    results = store.search(
        [1.0, 0.0, 0.0],
        document_id="doc-2"
    )

    assert len(results) == 1
    assert results[0].chunk.document_id == "doc-2"


def test_delete_document(store):
    chunks = [
        make_chunk("chunk-1", "doc-1"),
        make_chunk("chunk-2", "doc-1"),
        make_chunk("chunk-3", "doc-2")
    ]

    store.upsert(
        chunks,
        [[1.0, 0.0, 0.0]] * 3
    )

    store.delete_document("doc-1")

    assert store.count() == 1
    assert store.get_chunk_ids() == {"chunk-3"}


def test_delete_chunks(store):
    chunks = [
        make_chunk("chunk-1"),
        make_chunk("chunk-2")
    ]

    store.upsert(
        chunks,
        [[1.0, 0.0, 0.0]] * 2
    )

    store.delete_chunks(["chunk-1"])

    assert store.get_chunk_ids() == {"chunk-2"}


def test_delete_empty_chunk_list(store):
    store.upsert(
        [make_chunk()],
        [[1.0, 0.0, 0.0]]
    )

    store.delete_chunks([])

    assert store.count() == 1


def test_persistence(tmp_path):
    path = tmp_path / "persistent"

    first = ChromaVectorStore(
        path=path,
        model_id="test-model",
        dimensions=3
    )

    first.upsert(
        [make_chunk()],
        [[1.0, 0.0, 0.0]]
    )

    second = ChromaVectorStore(
        path=path,
        model_id="test-model",
        dimensions=3
    )

    assert second.count() == 1
    assert second.get_chunk_ids() == {"chunk-1"}

    results = second.search([1.0, 0.0, 0.0])

    assert results[0].chunk.chunk_id == "chunk-1"


def test_incompatible_embedding_model(tmp_path):
    path = tmp_path / "chroma"

    ChromaVectorStore(
        path=path,
        model_id="model-a",
        dimensions=3
    )

    with pytest.raises(ValueError):
        ChromaVectorStore(
            path=path,
            model_id="model-b",
            dimensions=3
        )


@pytest.mark.parametrize(
    "embedding",
    [
        [1.0, 0.0],
        [0.0, 0.0, 0.0],
        [float("nan"), 0.0, 1.0],
        [float("inf"), 0.0, 1.0]
    ]
)
def test_invalid_embedding(store, embedding):
    with pytest.raises(ValueError):
        store.upsert([make_chunk()], [embedding])


def test_mismatched_chunk_and_embedding_count(store):
    with pytest.raises(ValueError):
        store.upsert([make_chunk()], [])


def test_invalid_k(store):
    with pytest.raises(ValueError):
        store.search(
            [1.0, 0.0, 0.0],
            k=0
        )
