
import re
from unittest.mock import patch

import pytest

from personal_ai_assistant.rag.document import Document
from personal_ai_assistant.rag.text_chunker import TextChunker


@pytest.fixture
def mock_tokenizer():
    with patch(
        "personal_ai_assistant.rag."
        "text_chunker.AutoTokenizer.from_pretrained"
    ) as constructor:
        tokenizer = constructor.return_value
        tokenizer.is_fast = True

        def tokenize(text, **kwargs):
            return {
                "offset_mapping": [
                    match.span()
                    for match in re.finditer(r"\S+", text)
                ]
            }

        tokenizer.side_effect = tokenize

        yield tokenizer


def make_document(text, page=None):
    return Document(
        document_id="document-1",
        source="test.txt",
        text=text,
        page=page
    )


def test_single_chunk(mock_tokenizer):
    chunker = TextChunker(chunk_size=5, overlap=1)

    chunks = chunker.chunk(
        make_document("one two three")
    )

    assert len(chunks) == 1
    assert chunks[0].text == "one two three"
    assert chunks[0].token_count == 3


def test_overlapping_chunks(mock_tokenizer):
    chunker = TextChunker(chunk_size=4, overlap=2)

    chunks = chunker.chunk(
        make_document("one two three four five six")
    )

    assert len(chunks) == 2
    assert chunks[0].text == "one two three four"
    assert chunks[1].text == "three four five six"


def test_chunking_without_overlap(mock_tokenizer):
    chunker = TextChunker(chunk_size=2, overlap=0)

    chunks = chunker.chunk(
        make_document("one two three four five")
    )

    assert len(chunks) == 3

    assert [chunk.text for chunk in chunks] == [
        "one two",
        "three four",
        "five",
    ]


def test_empty_document(mock_tokenizer):
    chunker = TextChunker()

    assert chunker.chunk(make_document("")) == []


def test_metadata_preserved(mock_tokenizer):
    chunker = TextChunker()

    chunk = chunker.chunk(
        make_document("Hello world", page=7)
    )[0]

    assert chunk.document_id == "document-1"
    assert chunk.source == "test.txt"
    assert chunk.page == 7
    assert chunk.chunk_index == 0


def test_chunk_ids_are_deterministic(mock_tokenizer):
    chunker = TextChunker()

    document = make_document("Hello world")

    first = chunker.chunk(document)
    second = chunker.chunk(document)

    assert first[0].chunk_id == second[0].chunk_id


def test_changed_text_changes_chunk_id(mock_tokenizer):
    chunker = TextChunker()

    first = chunker.chunk(make_document("Hello"))
    second = chunker.chunk(make_document("Goodbye"))

    assert first[0].chunk_id != second[0].chunk_id


def test_different_pages_have_different_ids(mock_tokenizer):
    chunker = TextChunker()

    first = chunker.chunk(make_document("Hello", page=1))
    second = chunker.chunk(make_document("Hello", page=2))

    assert first[0].chunk_id != second[0].chunk_id


def test_original_formatting_preserved(mock_tokenizer):
    chunker = TextChunker()

    text = "Hello World!\nPython is great."

    chunks = chunker.chunk(make_document(text))

    assert chunks[0].text == text


@pytest.mark.parametrize(
    "size, overlap",
    [
        (0, 0),
        (-1, 0),
        (10, -1),
        (10, 10),
        (10, 11),
    ]
)
def test_invalid_configuration(size, overlap):
    with pytest.raises(ValueError):
        TextChunker(
            chunk_size=size,
            overlap=overlap
        )
