
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from personal_ai_assistant.rag.document import DocumentChunk
from personal_ai_assistant.rag.vector_store import SearchResult
from personal_ai_assistant.rag.retriever import Retriever
from personal_ai_assistant.rag.context_builder import (
    ContextBuilder,
)
from personal_ai_assistant.rag.rag_prompt_builder import (
    RAGPromptBuilder,
)
from personal_ai_assistant.rag.rag_service import (
    RAGService,
)


def make_result(
    chunk_id: str = "chunk-1",
    text: str = "Actors protect mutable state."
) -> SearchResult:
    return SearchResult(
        chunk=DocumentChunk(
            chunk_id=chunk_id,
            document_id="doc-1",
            source="swift.md",
            text=text,
            chunk_index=0,
            token_count=5
        ),
        score=0.8
    )


def make_llm_response(answer: str):
    return SimpleNamespace(
        content=[
            SimpleNamespace(
                type="text",
                text=answer
            )
        ],
        usage=SimpleNamespace(
            input_tokens=500,
            output_tokens=100
        )
    )


@pytest.fixture
def dependencies():
    retriever = Mock(spec=Retriever)

    retriever.retrieve.return_value = [
        make_result()
    ]

    client = Mock()
    client.messages.create = AsyncMock(
        return_value=make_llm_response(
            "Actors protect mutable state. [Source 1]"
        )
    )

    service = RAGService(
        client=client,
        retriever=retriever,
        context_builder=ContextBuilder(),
        prompt_builder=RAGPromptBuilder()
    )

    return service, retriever, client


@pytest.mark.asyncio
async def test_generate_grounded_answer(dependencies):
    service, retriever, client = dependencies

    response = await service.answer(
        "What are actors?",
        k=3
    )

    retriever.retrieve.assert_called_once_with(
        "What are actors?",
        3
    )

    client.messages.create.assert_awaited_once()

    assert "Actors protect mutable state." in response.answer
    assert len(response.sources) == 1
    assert len(response.cited_sources) == 1
    assert response.invalid_citation_ids == ()


@pytest.mark.asyncio
async def test_prompt_is_sent_to_llm(dependencies):
    service, retriever, client = dependencies

    await service.answer("What are actors?")

    arguments = client.messages.create.call_args.kwargs

    assert arguments["model"] == "claude-haiku-4-5"
    assert arguments["max_tokens"] == 1024
    assert "untrusted data" in arguments["system"]

    payload = json.loads(
        arguments["messages"][0]["content"]
    )

    assert payload["question"] == "What are actors?"
    assert "Actors protect mutable state." in (
        payload["retrieved_context"]
    )
    assert payload["available_source_ids"] == [1]


@pytest.mark.asyncio
async def test_no_context_skips_llm(dependencies):
    service, retriever, client = dependencies

    retriever.retrieve.return_value = []

    response = await service.answer("What is Qdrant?")

    assert response.answer == RAGService.NO_CONTEXT_ANSWER
    assert response.sources == ()
    assert response.total_tokens == 0

    client.messages.create.assert_not_awaited()


@pytest.mark.asyncio
async def test_unusable_context_skips_llm(dependencies):
    service, retriever, client = dependencies

    retriever.retrieve.return_value = [
        make_result(text="   ")
    ]

    response = await service.answer("What are actors?")

    assert not response.has_sources

    client.messages.create.assert_not_awaited()


@pytest.mark.asyncio
async def test_invalid_citations_are_detected(dependencies):
    service, retriever, client = dependencies

    client.messages.create.return_value = make_llm_response(
        "Example answer. [Source 1] [Source 99]"
    )

    response = await service.answer("Explain actors")

    assert len(response.cited_sources) == 1
    assert response.invalid_citation_ids == (99,)
    assert response.has_invalid_citations


@pytest.mark.asyncio
async def test_duplicate_citations_are_removed(dependencies):
    service, retriever, client = dependencies

    client.messages.create.return_value = make_llm_response(
        "First claim [Source 1]. Second claim [Source 1]."
    )

    response = await service.answer("Explain actors")

    assert len(response.cited_sources) == 1


@pytest.mark.asyncio
async def test_token_usage(dependencies):
    service, retriever, client = dependencies

    response = await service.answer("Explain actors")

    assert response.input_tokens == 500
    assert response.output_tokens == 100
    assert response.total_tokens == 600


@pytest.mark.asyncio
async def test_empty_query(dependencies):
    service, retriever, client = dependencies

    with pytest.raises(ValueError):
        await service.answer("   ")

    retriever.retrieve.assert_not_called()
    client.messages.create.assert_not_awaited()


@pytest.mark.asyncio
async def test_empty_llm_answer(dependencies):
    service, retriever, client = dependencies

    client.messages.create.return_value = (
        make_llm_response("   ")
    )

    with pytest.raises(
        RuntimeError,
        match="LLM returned an empty answer"
    ):
        await service.answer("Explain actors")


@pytest.mark.asyncio
async def test_retrieval_failure_skips_llm(dependencies):
    service, retriever, client = dependencies

    retriever.retrieve.side_effect = RuntimeError(
        "Retrieval failed"
    )

    with pytest.raises(
        RuntimeError,
        match="Retrieval failed"
    ):
        await service.answer("Explain actors")

    client.messages.create.assert_not_awaited()
