"""Verify opt-in knowledge mode preserves the application's local-only policy."""
import asyncio
from decimal import Decimal
import json
import unittest

from personal_ai_assistant.application import (
    ApplicationRequest, ExecutionContext, ExecutionMode, ScopedSession, build_application,
)
from personal_ai_assistant.capstone.exceptions import ProviderError
from personal_ai_assistant.capstone.models import AssistantResponse, Message, Role
from personal_ai_assistant.memory.context_budget import ContextBudget
from personal_ai_assistant.multi_agent.optimization import ModelCandidate, ModelPricing
from personal_ai_assistant.rag.adaptive_query_router import ClassifiedStrategy
from personal_ai_assistant.rag.document import DocumentChunk
from personal_ai_assistant.rag.evidence_evaluator import EvidenceAssessment
from personal_ai_assistant.rag.query_transformation import GeneratedQueries
from personal_ai_assistant.rag.vector_store import SearchResult
from personal_ai_assistant.routing import ModelBinding, ModelProfile, ModelLocation, RoutingRequirements, PrivacyLevel

QUESTION = "How does Docling work?"


class Storage:
    def __init__(self, messages=()):
        self.messages = list(messages)

    async def load(self):
        return list(self.messages)

    async def save(self, messages):
        self.messages = list(messages)


class Retriever:
    def __init__(self, empty=False):
        self.empty = empty
        self.calls = []

    def retrieve(self, query, k=5):
        self.calls.append(query)
        if self.empty:
            return []
        return [SearchResult(DocumentChunk("c", "d", "private.pdf", "private evidence", 0, 2), .8)]


class Provider:
    def __init__(self, name, *, status="sufficient", answer="Supported [Source 1]"):
        self.name, self.status, self.answer = name, status, answer
        self.structured_calls, self.text_calls = [], []

    async def generate_structured(self, messages, response_model):
        self.structured_calls.append((messages, response_model))
        if response_model is ClassifiedStrategy:
            return response_model(strategy="direct")
        if response_model is GeneratedQueries:
            return response_model(queries=["Docling document processing"])
        assert response_model is EvidenceAssessment
        return response_model(status=self.status, reason="test",
                              missing_information=[] if self.status == "sufficient" else ["extra"])

    async def generate(self, messages):
        self.text_calls.append(messages)
        return AssistantResponse(Message(Role.ASSISTANT, self.answer), self.name)


def binding(provider, location, capabilities=("text", "structured")):
    return ModelBinding(ModelProfile(ModelCandidate(provider.name, frozenset(capabilities),
        .9, ModelPricing(Decimal(0), Decimal(0))), location, ContextBudget(16384, 1024, 256)), provider)


def context(principal="alice"):
    return ExecutionContext("request", principal, asyncio.get_running_loop().time() + 5,
                            RoutingRequirements(PrivacyLevel.PUBLIC, frozenset({"cloud"})))


def setup(*, status="sufficient", answer="Supported [Source 1]", enabled=True,
          local_capabilities=("text", "structured"), empty=False, history=()):
    local = Provider("local", status=status, answer=answer)
    cloud = Provider("cloud")
    storage = Storage(history)
    retriever = Retriever(empty=empty)
    session = ScopedSession("alice", storage, retriever, corrective_rag=enabled)
    app = build_application([binding(local, ModelLocation.LOCAL, local_capabilities),
                             binding(cloud, ModelLocation.CLOUD)], {"s": session})
    return app, local, cloud, storage, retriever


class ApplicationCorrectiveRAGTests(unittest.IsolatedAsyncioTestCase):
    async def test_private_evaluation_and_generation_even_with_cloud_authorized(self):
        app, local, cloud, storage, retriever = setup()
        result = await app.execute(ApplicationRequest(QUESTION, "s", ExecutionMode.KNOWLEDGE), context())
        self.assertEqual(result.model_names, ("local",))
        self.assertEqual(result.sources[0].document_id, "d")
        self.assertEqual(len(local.structured_calls), 1)
        self.assertIs(local.structured_calls[0][1], EvidenceAssessment)
        self.assertIn("private evidence", local.structured_calls[0][0][-1].content)
        self.assertIn("private evidence", local.text_calls[0][-1].content)
        self.assertEqual(cloud.structured_calls, [])
        self.assertEqual(cloud.text_calls, [])
        self.assertEqual(len(storage.messages), 2)
        self.assertEqual(retriever.calls, [QUESTION])

    async def test_partial_evidence_abstains_and_skips_generation(self):
        app, local, cloud, storage, _ = setup(status="partial")
        result = await app.execute(ApplicationRequest(QUESTION, "s", ExecutionMode.KNOWLEDGE), context())
        self.assertIn("enough information", result.content)
        self.assertEqual(result.sources, ())
        self.assertEqual(result.model_names, ())
        self.assertTrue(local.structured_calls)
        self.assertFalse(local.text_calls or cloud.structured_calls or cloud.text_calls)
        self.assertEqual(len(storage.messages), 2)

    async def test_no_local_structured_model_does_not_fall_back_to_cloud(self):
        app, local, cloud, _, _ = setup(local_capabilities=("text",))
        result = await app.execute(ApplicationRequest(QUESTION, "s", ExecutionMode.KNOWLEDGE), context())
        self.assertIn("enough information", result.content)
        self.assertFalse(local.text_calls or local.structured_calls or cloud.structured_calls or cloud.text_calls)

    async def test_cross_owner_never_retrieves(self):
        app, local, cloud, storage, retriever = setup()
        with self.assertRaises(PermissionError):
            await app.execute(ApplicationRequest(QUESTION, "s", ExecutionMode.KNOWLEDGE), context("bob"))
        self.assertFalse(retriever.calls or storage.messages)
        self.assertFalse(local.structured_calls or local.text_calls or cloud.structured_calls or cloud.text_calls)

    async def test_default_legacy_path_unchanged(self):
        app, local, cloud, _, retriever = setup(enabled=False, answer="Legacy text")
        result = await app.execute(ApplicationRequest(QUESTION, "s", ExecutionMode.KNOWLEDGE), context())
        self.assertEqual(result.content, "Legacy text")
        self.assertEqual(retriever.calls, [QUESTION])
        self.assertFalse(local.structured_calls or cloud.structured_calls or cloud.text_calls)
        self.assertEqual(len(local.text_calls), 1)

    async def test_invalid_or_missing_citation_not_persisted(self):
        for answer in ("Missing citation", "Invalid [Source 99]"):
            with self.subTest(answer=answer):
                app, _, cloud, storage, _ = setup(answer=answer)
                with self.assertRaises(ProviderError):
                    await app.execute(ApplicationRequest(QUESTION, "s", ExecutionMode.KNOWLEDGE), context())
                self.assertFalse(storage.messages or cloud.structured_calls or cloud.text_calls)

    async def test_conversational_intent_is_private_in_all_stages(self):
        app, local, cloud, storage, _ = setup(history=(Message(Role.USER, "private previous Docling context"),))
        result = await app.execute(ApplicationRequest("How does it work?", "s", ExecutionMode.KNOWLEDGE), context())
        self.assertEqual(result.model_names, ("local",))
        self.assertEqual([schema for _, schema in local.structured_calls],
                         [GeneratedQueries, EvidenceAssessment])
        prompt = json.loads(local.text_calls[0][-1].content)
        self.assertEqual(prompt["conversation_context"][0]["content"], "private previous Docling context")
        self.assertFalse(cloud.structured_calls or cloud.text_calls)
        self.assertEqual(len(storage.messages), 3)

    async def test_unconfigured_corrective_provider_fails_closed(self):
        app, _, _, _, retriever = setup()
        session, _ = app.contexts.resolve("s", "alice")
        result = await app.contexts.documents(session, QUESTION)
        self.assertEqual(result.sources, ())
        self.assertFalse(retriever.calls)
