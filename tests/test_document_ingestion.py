
from unittest.mock import Mock

import pytest

from personal_ai_assistant.rag.document import (
    Document,
    DocumentChunk,
)
from personal_ai_assistant.rag.document_loader import (
    DocumentLoader,
)
from personal_ai_assistant.rag.text_chunker import TextChunker
from personal_ai_assistant.rag.document_ingestion import (
    DocumentIngestionService,
)


@pytest.fixture
def dependencies():
    loader = Mock(spec=DocumentLoader)
    chunker = Mock(spec=TextChunker)

    loader.SUPPORTED_EXTENSIONS = {
        ".txt", ".md", ".pdf"
    }

    service = DocumentIngestionService(
        loader=loader,
        chunker=chunker
    )

    return service, loader, chunker


def test_ingest_document(tmp_path, dependencies):
    service, loader, chunker = dependencies

    path = tmp_path / "document.txt"

    document = Document(
        document_id="doc-1",
        source=str(path),
        text="Hello"
    )

    chunk = DocumentChunk(
        chunk_id="chunk-1",
        document_id="doc-1",
        source=str(path),
        text="Hello",
        chunk_index=0,
        token_count=1
    )

    loader.load.return_value = [document]
    chunker.chunk.return_value = [chunk]

    assert service.ingest(path) == [chunk]

    loader.load.assert_called_once_with(path)
    chunker.chunk.assert_called_once_with(document)


def test_ingest_multiple_pages(tmp_path, dependencies):
    service, loader, chunker = dependencies

    path = tmp_path / "document.pdf"

    documents = [
        Document("doc-1", str(path), "First", page=1),
        Document("doc-1", str(path), "Second", page=2),
    ]

    chunks = [
        DocumentChunk(
            chunk_id=f"chunk-{index}",
            document_id=document.document_id,
            source=document.source,
            text=document.text,
            chunk_index=0,
            token_count=1,
            page=document.page
        )
        for index, document in enumerate(documents)
    ]

    loader.load.return_value = documents
    chunker.chunk.side_effect = [
        [chunks[0]],
        [chunks[1]],
    ]

    assert service.ingest(path) == chunks
    assert chunker.chunk.call_count == 2


def test_ingest_empty_document(tmp_path, dependencies):
    service, loader, chunker = dependencies

    loader.load.return_value = []

    assert service.ingest(tmp_path / "empty.txt") == []

    chunker.chunk.assert_not_called()


def test_ingest_directory(tmp_path, dependencies):
    service, loader, _ = dependencies

    first = tmp_path / "first.txt"
    second = tmp_path / "second.md"
    unsupported = tmp_path / "ignored.csv"

    first.touch()
    second.touch()
    unsupported.touch()

    loader.load.return_value = []

    service.ingest_directory(tmp_path)

    assert loader.load.call_count == 2

    loader.load.assert_any_call(first)
    loader.load.assert_any_call(second)


def test_recursive_ingestion(tmp_path, dependencies):
    service, loader, _ = dependencies

    nested = tmp_path / "nested"
    nested.mkdir()

    path = nested / "document.txt"
    path.touch()

    loader.load.return_value = []

    service.ingest_directory(tmp_path)

    loader.load.assert_called_once_with(path)


def test_missing_directory(tmp_path, dependencies):
    service, _, _ = dependencies

    with pytest.raises(NotADirectoryError):
        service.ingest_directory(
            tmp_path / "missing"
        )


def test_empty_directory(tmp_path, dependencies):
    service, loader, _ = dependencies

    assert service.ingest_directory(tmp_path) == []

    loader.load.assert_not_called()
