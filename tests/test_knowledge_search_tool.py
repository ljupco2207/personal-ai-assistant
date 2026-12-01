
import json
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from personal_ai_assistant.capstone.knowledge_search_tool import (
    KnowledgeSearchArgs,
    KnowledgeSearchTool,
)
from personal_ai_assistant.rag.context_builder import ContextBuilder
from personal_ai_assistant.rag.document import DocumentChunk
from personal_ai_assistant.rag.vector_store import SearchResult


def make_search_result(
    chunk_id: str = "chunk-1",
    document_id: str = "doc-1",
    source: str = "/workspace/ai_engineering.md",
    text: str = "RAG retrieves external knowledge.",
    score: float = 0.9,
    page: int | None = None,
) -> SearchResult:

    return SearchResult(
        chunk=DocumentChunk(
            chunk_id=chunk_id,
            document_id=document_id,
            source=source,
            text=text,
            chunk_index=0,
            token_count=10,
            page=page,
        ),
        score=score,
    )


@pytest.fixture
def retriever():

    mock = Mock()
    mock.retrieve.return_value = [
        make_search_result()
    ]

    return mock


@pytest.fixture
def tool(retriever):

    return KnowledgeSearchTool(
        retriever=retriever,
        context_builder=ContextBuilder(),
    )


class TestKnowledgeSearchArgs:

    def test_default_k(self):

        args = KnowledgeSearchArgs(query="What is RAG?")

        assert args.k == 3

    def test_query_is_trimmed(self):

        args = KnowledgeSearchArgs(query="  RAG  ")

        assert args.query == "RAG"

    @pytest.mark.parametrize("query", ["", " ", "\n\t"])
    def test_empty_query(self, query):

        with pytest.raises(ValidationError):
            KnowledgeSearchArgs(query=query)

    @pytest.mark.parametrize("k", [0, -1, 11, 1000])
    def test_invalid_k(self, k):

        with pytest.raises(ValidationError):
            KnowledgeSearchArgs(query="RAG", k=k)

    @pytest.mark.parametrize("k", [1, 10])
    def test_valid_k_boundaries(self, k):

        args = KnowledgeSearchArgs(query="RAG", k=k)

        assert args.k == k

    def test_query_too_long(self):

        with pytest.raises(ValidationError):
            KnowledgeSearchArgs(query="a" * 2001)


class TestKnowledgeSearchTool:

    @pytest.mark.asyncio
    async def test_successful_search(self, tool):

        result = await tool.execute(
            KnowledgeSearchArgs(query="What is RAG?")
        )

        assert result["status"] == "results_found"
        assert result["source_count"] == 1
        assert "RAG retrieves external knowledge." in (
            result["context"]
        )

    @pytest.mark.asyncio
    async def test_retriever_arguments(self, tool, retriever):

        await tool.execute(
            KnowledgeSearchArgs(query="RAG", k=5)
        )

        retriever.retrieve.assert_called_once_with(
            "RAG", 5
        )

    @pytest.mark.asyncio
    async def test_no_results(self, tool, retriever):

        retriever.retrieve.return_value = []

        result = await tool.execute(
            KnowledgeSearchArgs(query="Unknown topic")
        )

        assert result["status"] == "no_results"
        assert result["context"] == ""
        assert result["sources"] == []
        assert result["source_count"] == 0

    @pytest.mark.asyncio
    async def test_source_metadata(self, tool):

        result = await tool.execute(
            KnowledgeSearchArgs(query="RAG")
        )

        source = result["sources"][0]

        assert source["source_id"] == 1
        assert source["document"] == "ai_engineering.md"
        assert source["document_id"] == "doc-1"
        assert source["chunk_id"] == "chunk-1"
        assert source["score"] == pytest.approx(0.9)
        assert source["page"] is None

    @pytest.mark.asyncio
    async def test_citation_identifier(self, tool):

        result = await tool.execute(
            KnowledgeSearchArgs(query="RAG")
        )

        search_id = result["search_id"]

        assert result["sources"][0]["citation"] == (
            f"[{search_id}:Source 1]"
        )

    @pytest.mark.asyncio
    async def test_unique_search_identifiers(self, tool):

        first = await tool.execute(
            KnowledgeSearchArgs(query="RAG")
        )

        second = await tool.execute(
            KnowledgeSearchArgs(query="RAG")
        )

        assert first["search_id"] != second["search_id"]

        assert first["sources"][0]["citation"] != (
            second["sources"][0]["citation"]
        )

    @pytest.mark.asyncio
    async def test_multiple_sources(self, tool, retriever):

        retriever.retrieve.return_value = [
            make_search_result(chunk_id="chunk-1"),
            make_search_result(
                chunk_id="chunk-2",
                document_id="doc-2",
                source="/workspace/python_testing.md",
                text="Pytest fixtures provide reusable setup.",
            ),
        ]

        result = await tool.execute(
            KnowledgeSearchArgs(query="Testing")
        )

        assert result["source_count"] == 2

        assert [
            source["source_id"]
            for source in result["sources"]
        ] == [1, 2]

        assert "[Source 1]" in result["context"]
        assert "[Source 2]" in result["context"]

    @pytest.mark.asyncio
    async def test_duplicate_chunks(self, tool, retriever):

        search_result = make_search_result()

        retriever.retrieve.return_value = [
            search_result,
            search_result,
        ]

        result = await tool.execute(
            KnowledgeSearchArgs(query="RAG")
        )

        assert result["source_count"] == 1

    @pytest.mark.asyncio
    async def test_pdf_page_metadata(self, tool, retriever):

        retriever.retrieve.return_value = [
            make_search_result(
                source="/workspace/guide.pdf",
                page=5,
            )
        ]

        result = await tool.execute(
            KnowledgeSearchArgs(query="RAG")
        )

        assert result["sources"][0]["page"] == 5
        assert "Page: 5" in result["context"]

    @pytest.mark.asyncio
    async def test_absolute_path_not_exposed(self, tool):

        result = await tool.execute(
            KnowledgeSearchArgs(query="RAG")
        )

        assert "/workspace/" not in json.dumps(result)

    @pytest.mark.asyncio
    async def test_context_budget(self, retriever):

        tool = KnowledgeSearchTool(
            retriever=retriever,
            context_builder=ContextBuilder(
                max_characters=10,
            ),
        )

        result = await tool.execute(
            KnowledgeSearchArgs(query="RAG")
        )

        assert result["status"] == "no_results"
        assert result["source_count"] == 0

    @pytest.mark.asyncio
    async def test_json_serializable_result(self, tool):

        result = await tool.execute(
            KnowledgeSearchArgs(query="RAG")
        )

        serialized = json.dumps(result)

        assert json.loads(serialized) == result

    @pytest.mark.asyncio
    async def test_retrieval_error(self, tool, retriever):

        retriever.retrieve.side_effect = RuntimeError(
            "Vector database unavailable"
        )

        with pytest.raises(
            RuntimeError,
            match="Vector database unavailable",
        ):
            await tool.execute(
                KnowledgeSearchArgs(query="RAG")
            )
