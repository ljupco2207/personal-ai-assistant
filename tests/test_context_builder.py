
import pytest

from personal_ai_assistant.rag.document import DocumentChunk
from personal_ai_assistant.rag.vector_store import SearchResult
from personal_ai_assistant.rag.context_builder import (
    ContextBuilder,
)


def make_result(
    chunk_id: str = "chunk-1",
    text: str = "Actors protect mutable state.",
    page: int | None = None,
    score: float = 0.8
) -> SearchResult:
    return SearchResult(
        chunk=DocumentChunk(
            chunk_id=chunk_id,
            document_id="doc-1",
            source="/workspace/swift.md",
            text=text,
            chunk_index=0,
            token_count=5,
            page=page
        ),
        score=score
    )


def test_build_context():
    builder = ContextBuilder()

    context = builder.build([make_result()])

    assert "[Source 1]" in context.text
    assert "Document: swift.md" in context.text
    assert "Actors protect mutable state." in context.text
    assert len(context.sources) == 1


def test_source_metadata():
    builder = ContextBuilder()

    context = builder.build([
        make_result(page=7, score=0.9)
    ])

    source = context.sources[0]

    assert source.source_id == 1
    assert source.chunk_id == "chunk-1"
    assert source.document_id == "doc-1"
    assert source.source == "/workspace/swift.md"
    assert source.page == 7
    assert source.score == 0.9
    assert "Page: 7" in context.text


def test_sequential_source_ids():
    builder = ContextBuilder()

    context = builder.build([
        make_result("A"),
        make_result("B"),
        make_result("C")
    ])

    assert [
        source.source_id
        for source in context.sources
    ] == [1, 2, 3]


def test_duplicate_chunks_are_removed():
    builder = ContextBuilder()

    result = make_result()

    context = builder.build([result, result])

    assert len(context.sources) == 1


def test_empty_chunk_is_skipped():
    builder = ContextBuilder()

    context = builder.build([
        make_result(text="   ")
    ])

    assert context.text == ""
    assert context.sources == ()


def test_empty_results():
    context = ContextBuilder().build([])

    assert context.text == ""
    assert context.sources == ()


def test_context_character_limit():
    builder = ContextBuilder(max_characters=100)

    context = builder.build([
        make_result("A", text="A" * 500),
        make_result("B", text="Short content")
    ])

    assert len(context.text) <= 100
    assert len(context.sources) == 1
    assert context.sources[0].chunk_id == "B"
    assert context.sources[0].source_id == 1


def test_invalid_context_limit():
    with pytest.raises(ValueError):
        ContextBuilder(max_characters=0)
