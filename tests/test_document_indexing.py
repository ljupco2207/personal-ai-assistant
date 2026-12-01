
from pathlib import Path
from unittest.mock import Mock

import pytest

from personal_ai_assistant.rag.document import DocumentChunk
from personal_ai_assistant.rag.document_indexing import (
    DocumentIndexingService,
    IndexingResult,
)
from personal_ai_assistant.rag.document_ingestion import (
    DocumentIngestionService,
)
from personal_ai_assistant.rag.embedding_provider import (
    EmbeddingProvider,
)
from personal_ai_assistant.rag.vector_store import VectorStore


def make_chunk(chunk_id: str) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        document_id="doc-1",
        source="document.md",
        text=f"Content {chunk_id}",
        chunk_index=0,
        token_count=2
    )


@pytest.fixture
def dependencies():
    ingestion = Mock(spec=DocumentIngestionService)
    provider = Mock(spec=EmbeddingProvider)
    store = Mock(spec=VectorStore)

    service = DocumentIndexingService(
        ingestion=ingestion,
        embedding_provider=provider,
        vector_store=store
    )

    return service, ingestion, provider, store


def test_initial_indexing(dependencies):
    service, ingestion, provider, store = dependencies

    chunk = make_chunk("A")

    ingestion.ingest_directory.return_value = [chunk]
    store.get_chunk_ids.return_value = set()
    provider.embed.return_value = [[1.0, 0.0]]
    store.count.return_value = 1

    result = service.synchronize(Path("workspace"))

    assert result == IndexingResult(1, 0, 0, 1)

    provider.embed.assert_called_once_with(
        [chunk.text]
    )

    store.upsert.assert_called_once_with(
        [chunk],
        [[1.0, 0.0]]
    )

    store.delete_chunks.assert_not_called()


def test_unchanged_chunks_are_not_embedded(dependencies):
    service, ingestion, provider, store = dependencies

    ingestion.ingest_directory.return_value = [
        make_chunk("A"),
        make_chunk("B")
    ]

    store.get_chunk_ids.return_value = {"A", "B"}
    store.count.return_value = 2

    result = service.synchronize(Path("workspace"))

    assert result == IndexingResult(0, 0, 2, 2)

    provider.embed.assert_not_called()
    store.upsert.assert_not_called()
    store.delete_chunks.assert_not_called()


def test_add_new_chunk(dependencies):
    service, ingestion, provider, store = dependencies

    new_chunk = make_chunk("B")

    ingestion.ingest_directory.return_value = [
        make_chunk("A"),
        new_chunk
    ]

    store.get_chunk_ids.return_value = {"A"}
    provider.embed.return_value = [[0.0, 1.0]]
    store.count.return_value = 2

    result = service.synchronize(Path("workspace"))

    assert result == IndexingResult(1, 0, 1, 2)

    provider.embed.assert_called_once_with(
        [new_chunk.text]
    )

    store.upsert.assert_called_once_with(
        [new_chunk],
        [[0.0, 1.0]]
    )

    store.delete_chunks.assert_not_called()


def test_replace_modified_chunk(dependencies):
    service, ingestion, provider, store = dependencies

    new_chunk = make_chunk("B")

    ingestion.ingest_directory.return_value = [
        new_chunk
    ]

    store.get_chunk_ids.return_value = {"A"}
    provider.embed.return_value = [[1.0, 0.0]]
    store.count.return_value = 1

    result = service.synchronize(Path("workspace"))

    assert result == IndexingResult(1, 1, 0, 1)

    store.upsert.assert_called_once_with(
        [new_chunk],
        [[1.0, 0.0]]
    )

    store.delete_chunks.assert_called_once_with(
        ["A"]
    )

    operations = [
        call[0] for call in store.method_calls
    ]

    assert operations.index("upsert") < operations.index(
        "delete_chunks"
    )


def test_delete_obsolete_chunk(dependencies):
    service, ingestion, provider, store = dependencies

    ingestion.ingest_directory.return_value = [
        make_chunk("A")
    ]

    store.get_chunk_ids.return_value = {"A", "B"}
    store.count.return_value = 1

    result = service.synchronize(Path("workspace"))

    assert result == IndexingResult(0, 1, 1, 1)

    provider.embed.assert_not_called()
    store.upsert.assert_not_called()

    store.delete_chunks.assert_called_once_with(
        ["B"]
    )


def test_empty_workspace_removes_all_chunks(dependencies):
    service, ingestion, provider, store = dependencies

    ingestion.ingest_directory.return_value = []
    store.get_chunk_ids.return_value = {"A", "B"}
    store.count.return_value = 0

    result = service.synchronize(Path("workspace"))

    assert result == IndexingResult(0, 2, 0, 0)

    provider.embed.assert_not_called()

    store.delete_chunks.assert_called_once_with(
        ["A", "B"]
    )


def test_embedding_failure_preserves_old_chunks(dependencies):
    service, ingestion, provider, store = dependencies

    ingestion.ingest_directory.return_value = [
        make_chunk("B")
    ]

    store.get_chunk_ids.return_value = {"A"}

    provider.embed.side_effect = RuntimeError(
        "Embedding failed"
    )

    with pytest.raises(RuntimeError):
        service.synchronize(Path("workspace"))

    store.upsert.assert_not_called()
    store.delete_chunks.assert_not_called()


def test_upsert_failure_preserves_old_chunks(dependencies):
    service, ingestion, provider, store = dependencies

    ingestion.ingest_directory.return_value = [
        make_chunk("B")
    ]

    store.get_chunk_ids.return_value = {"A"}
    provider.embed.return_value = [[1.0, 0.0]]

    store.upsert.side_effect = RuntimeError(
        "Database write failed"
    )

    with pytest.raises(RuntimeError):
        service.synchronize(Path("workspace"))

    store.delete_chunks.assert_not_called()


def test_ingestion_failure_preserves_index(dependencies):
    service, ingestion, provider, store = dependencies

    ingestion.ingest_directory.side_effect = RuntimeError(
        "Document loading failed"
    )

    with pytest.raises(RuntimeError):
        service.synchronize(Path("workspace"))

    provider.embed.assert_not_called()
    store.upsert.assert_not_called()
    store.delete_chunks.assert_not_called()
