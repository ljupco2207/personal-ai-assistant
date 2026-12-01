
from personal_ai_assistant.rag.context_builder import (
    SourceReference,
)
from personal_ai_assistant.rag.rag_response import (
    RAGResponse,
)


def test_total_tokens():
    response = RAGResponse(
        answer="Example answer",
        sources=(),
        cited_sources=(),
        invalid_citation_ids=(),
        input_tokens=500,
        output_tokens=200
    )

    assert response.total_tokens == 700


def test_empty_response_properties():
    response = RAGResponse(
        answer="Insufficient information",
        sources=(),
        cited_sources=(),
        invalid_citation_ids=()
    )

    assert not response.has_sources
    assert not response.has_citations
    assert not response.has_invalid_citations
    assert response.total_tokens == 0


def test_response_with_citations():
    source = SourceReference(
        source_id=1,
        chunk_id="chunk-1",
        document_id="doc-1",
        source="swift.md",
        page=None,
        score=0.8
    )

    response = RAGResponse(
        answer="Actors protect state. [Source 1]",
        sources=(source,),
        cited_sources=(source,),
        invalid_citation_ids=(9,)
    )

    assert response.has_sources
    assert response.has_citations
    assert response.has_invalid_citations
