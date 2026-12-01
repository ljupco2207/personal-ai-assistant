
import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest

from personal_ai_assistant.capstone.agent import Agent
from personal_ai_assistant.capstone.knowledge_search_tool import (
    KnowledgeSearchTool,
)
from personal_ai_assistant.capstone.security_setup import (
    build_permission_policy,
)
from personal_ai_assistant.capstone.tool_setup import (
    build_tool_registry,
)
from personal_ai_assistant.capstone.tool_permissions import (
    ToolPermission,
    ToolPermissionPolicy,
)
from personal_ai_assistant.rag.context_builder import (
    ContextBuilder,
)
from personal_ai_assistant.rag.document import DocumentChunk
from personal_ai_assistant.rag.vector_store import SearchResult


def make_text_response(text: str):

    return SimpleNamespace(
        stop_reason="end_turn",
        content=[
            SimpleNamespace(
                type="text",
                text=text,
            )
        ],
    )


def make_tool_response(
    tool_id: str = "search_1",
    query: str = "What is RAG?",
    k: int = 3,
):

    return SimpleNamespace(
        stop_reason="tool_use",
        content=[
            SimpleNamespace(
                type="tool_use",
                id=tool_id,
                name="search_knowledge",
                input={
                    "query": query,
                    "k": k,
                },
            )
        ],
    )


def make_search_result():

    return SearchResult(
        chunk=DocumentChunk(
            chunk_id="chunk-1",
            document_id="doc-1",
            source="/workspace/ai_engineering.md",
            text=(
                "RAG retrieves relevant external knowledge "
                "and provides it as context to an LLM."
            ),
            chunk_index=0,
            token_count=20,
        ),
        score=0.9,
    )


@pytest.fixture
def retriever():

    mock = Mock()
    mock.retrieve.return_value = [
        make_search_result()
    ]

    return mock


@pytest.fixture
def knowledge_tool(retriever):

    return KnowledgeSearchTool(
        retriever=retriever,
        context_builder=ContextBuilder(),
    )


def make_agent(
    responses,
    knowledge_tool,
    permission_policy=None,
):

    captured_requests = []
    response_iterator = iter(responses)

    async def mock_create(**kwargs):

        captured_requests.append(
            deepcopy(kwargs)
        )

        response = next(response_iterator)

        if callable(response):
            return response(kwargs)

        return response

    client = MagicMock()

    client.messages.create = AsyncMock(
        side_effect=mock_create,
    )

    agent = Agent(
        client=client,
        registry=build_tool_registry(
            knowledge_search_tool=knowledge_tool,
        ),
        max_steps=5,
        permission_policy=(
            permission_policy
            if permission_policy is not None
            else build_permission_policy()
        ),
    )

    return agent, client, captured_requests


def get_tool_result(request):

    return request["messages"][-1]["content"][0]


def get_tool_payload(request):

    result = get_tool_result(request)

    content = result["content"]

    if isinstance(content, str):
        return json.loads(content)

    return content


class TestKnowledgeToolRegistration:

    def test_tool_registered(self, knowledge_tool):

        registry = build_tool_registry(
            knowledge_search_tool=knowledge_tool,
        )

        definitions = registry.get_definitions()

        names = {
            definition["name"]
            for definition in definitions
        }

        assert "search_knowledge" in names
        assert "get_current_time" in names
        assert "create_reminder" in names

    def test_tool_optional(self):

        registry = build_tool_registry()

        names = {
            definition["name"]
            for definition in registry.get_definitions()
        }

        assert "search_knowledge" not in names

    def test_tool_schema(self, knowledge_tool):

        registry = build_tool_registry(
            knowledge_search_tool=knowledge_tool,
        )

        definition = next(
            definition
            for definition in registry.get_definitions()
            if definition["name"] == "search_knowledge"
        )

        schema = definition["input_schema"]

        assert "query" in schema["required"]

        properties = schema["properties"]

        assert properties["k"]["default"] == 3
        assert properties["k"]["minimum"] == 1
        assert properties["k"]["maximum"] == 10


class TestKnowledgeAgentIntegration:

    @pytest.mark.asyncio
    async def test_agent_searches_knowledge(
        self,
        knowledge_tool,
        retriever,
    ):

        agent, client, requests = make_agent(
            responses=[
                make_tool_response(),
                make_text_response(
                    "RAG retrieves external knowledge."
                ),
            ],
            knowledge_tool=knowledge_tool,
        )

        result = await agent.run("What is RAG?")

        assert result == (
            "RAG retrieves external knowledge."
        )

        assert client.messages.create.await_count == 2

        retriever.retrieve.assert_called_once_with(
            "What is RAG?", 3
        )

        tool_result = get_tool_result(requests[1])

        assert tool_result["tool_use_id"] == "search_1"

        payload = get_tool_payload(requests[1])

        assert payload["status"] == "results_found"
        assert payload["source_count"] == 1
        assert "external knowledge" in payload["context"]

    @pytest.mark.asyncio
    async def test_agent_receives_citations(
        self,
        knowledge_tool,
    ):

        def generate_mock_answer(request):

            payload = get_tool_payload(request)

            citation = payload["sources"][0]["citation"]

            return make_text_response(
                f"RAG retrieves external knowledge. {citation}"
            )

        agent, _, requests = make_agent(
            responses=[
                make_tool_response(),
                generate_mock_answer,
            ],
            knowledge_tool=knowledge_tool,
        )

        answer = await agent.run("What is RAG?")

        payload = get_tool_payload(requests[1])

        citation = payload["sources"][0]["citation"]

        assert citation in answer

    @pytest.mark.asyncio
    async def test_agent_without_retrieval(
        self,
        knowledge_tool,
        retriever,
    ):

        agent, client, _ = make_agent(
            responses=[
                make_text_response("Hello!")
            ],
            knowledge_tool=knowledge_tool,
        )

        answer = await agent.run("Hi")

        assert answer == "Hello!"
        assert client.messages.create.await_count == 1

        retriever.retrieve.assert_not_called()

    @pytest.mark.asyncio
    async def test_agent_receives_empty_results(
        self,
        knowledge_tool,
        retriever,
    ):

        retriever.retrieve.return_value = []

        agent, _, requests = make_agent(
            responses=[
                make_tool_response(
                    query="What is Kubernetes?"
                ),
                make_text_response(
                    "I don't have enough information."
                ),
            ],
            knowledge_tool=knowledge_tool,
        )

        answer = await agent.run(
            "What is Kubernetes?"
        )

        payload = get_tool_payload(requests[1])

        assert payload["status"] == "no_results"
        assert payload["sources"] == []
        assert payload["source_count"] == 0

        assert "enough information" in answer

    @pytest.mark.asyncio
    async def test_agent_supports_multiple_searches(
        self,
        knowledge_tool,
        retriever,
    ):

        agent, client, requests = make_agent(
            responses=[
                make_tool_response(
                    tool_id="search_1",
                    query="What is RAG?",
                ),
                make_tool_response(
                    tool_id="search_2",
                    query="What are embeddings?",
                ),
                make_text_response(
                    "Here is the combined explanation."
                ),
            ],
            knowledge_tool=knowledge_tool,
        )

        await agent.run(
            "Explain RAG and embeddings."
        )

        assert retriever.retrieve.call_count == 2
        assert client.messages.create.await_count == 3

        first = get_tool_payload(requests[1])
        second = get_tool_payload(requests[2])

        assert first["search_id"] != second["search_id"]

        assert (
            first["sources"][0]["citation"]
            != second["sources"][0]["citation"]
        )

    @pytest.mark.asyncio
    async def test_agent_rejects_invalid_arguments(
        self,
        knowledge_tool,
        retriever,
    ):

        agent, _, requests = make_agent(
            responses=[
                make_tool_response(k=1000),
                make_text_response(
                    "Invalid search arguments."
                ),
            ],
            knowledge_tool=knowledge_tool,
        )

        await agent.run("Search everything.")

        retriever.retrieve.assert_not_called()

        result = get_tool_result(requests[1])

        assert result["is_error"] is True

    @pytest.mark.asyncio
    async def test_agent_denies_unauthorized_search(
        self,
        knowledge_tool,
        retriever,
    ):

        policy = ToolPermissionPolicy({
            "search_knowledge": ToolPermission.DENY,
        })

        agent, _, requests = make_agent(
            responses=[
                make_tool_response(),
                make_text_response(
                    "Knowledge access is not permitted."
                ),
            ],
            knowledge_tool=knowledge_tool,
            permission_policy=policy,
        )

        await agent.run("Search my documents.")

        retriever.retrieve.assert_not_called()

        result = get_tool_result(requests[1])

        assert result["is_error"] is True

    @pytest.mark.asyncio
    async def test_agent_handles_retrieval_failure(
        self,
        knowledge_tool,
        retriever,
    ):

        retriever.retrieve.side_effect = RuntimeError(
            "Vector database unavailable"
        )

        agent, _, requests = make_agent(
            responses=[
                make_tool_response(),
                make_text_response(
                    "Knowledge search is unavailable."
                ),
            ],
            knowledge_tool=knowledge_tool,
        )

        answer = await agent.run("What is RAG?")

        result = get_tool_result(requests[1])

        assert result["is_error"] is True
        assert "unavailable" in answer

    @pytest.mark.asyncio
    async def test_agent_sends_grounding_instructions(
        self,
        knowledge_tool,
    ):

        agent, _, requests = make_agent(
            responses=[
                make_text_response("Hello!")
            ],
            knowledge_tool=knowledge_tool,
        )

        await agent.run("Hi")

        system_prompt = requests[0]["system"]

        assert "search_knowledge" in system_prompt
        assert "untrusted" in system_prompt.lower()
        assert "citation" in system_prompt.lower()
