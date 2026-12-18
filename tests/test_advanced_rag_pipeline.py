"""Offline end-to-end tests of corrective retrieval and grounded answer generation."""
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock

from personal_ai_assistant.capstone.exceptions import ProviderError
from personal_ai_assistant.capstone.models import Message, Role
from personal_ai_assistant.rag.adaptive_query_router import AdaptiveQueryRouter
from personal_ai_assistant.rag.context_builder import ContextBuilder
from personal_ai_assistant.rag.corrective_retriever import CorrectiveRetriever
from personal_ai_assistant.rag.document import DocumentChunk
from personal_ai_assistant.rag.evidence_evaluator import EvidenceAssessment, EvidenceEvaluator, EvidenceStatus
from personal_ai_assistant.rag.parent_child_chunker import build_parent_groups
from personal_ai_assistant.rag.parent_child_retriever import ParentChildRetriever
from personal_ai_assistant.rag.parent_document_store import SQLiteParentDocumentStore
from personal_ai_assistant.rag.query_transformation import (
    GeneratedHypotheticalDocument, GeneratedQueries, QueryStrategy, QueryTransformer,
)
from personal_ai_assistant.rag.rag_prompt_builder import RAGPromptBuilder
from personal_ai_assistant.rag.rag_service import RAGService
from personal_ai_assistant.rag.transformed_retriever import TransformedRetriever
from personal_ai_assistant.rag.vector_store import SearchResult

QUESTION = "How does Docling work?"
HYPOTHETICAL = ("Hypothetical imagined system employs a fictitious algorithm for detecting tables. "
                "The passage presents only a possible method. It is not verified factual information.")


def hit(key, text, *, page=4, section="Tables", token_count=10):
    return SearchResult(DocumentChunk(key, "doc", "report.pdf", text, 0, token_count,
                                     page=page, section=section), .8)


def verdict(status, *gaps):
    return EvidenceAssessment(status=status, reason="test", missing_information=list(gaps))


class Provider:
    def __init__(self, verdicts, generated=("Docling table recognition",)):
        self.verdicts = iter(verdicts)
        self.generated = list(generated)
        self.evaluations = []
        self.transformations = []

    async def generate_structured(self, messages, response_model):
        payload = json.loads(messages[-1].content)
        if response_model is GeneratedHypotheticalDocument:
            return response_model(document=HYPOTHETICAL)
        if response_model is GeneratedQueries:
            self.transformations.append(payload)
            return response_model(queries=self.generated)
        self.evaluations.append(payload)
        return next(self.verdicts)


class Retriever:
    def __init__(self, hits):
        self.hits = hits
        self.calls = []

    def retrieve(self, query, k=5):
        self.calls.append(query)
        return self.hits.get(query, [])[:k]


def setup(hits, verdicts, *, context_limit=12000, answer="Uses TableFormer. [Source 1]",
          max_corrections=2, expanded=None):
    provider = Provider(verdicts)
    base = Retriever(hits)
    retriever = expanded(base) if expanded else base
    transformed = TransformedRetriever(retriever, QueryTransformer(provider), dense_retriever=retriever)
    corrective = CorrectiveRetriever(AdaptiveQueryRouter(), transformed, EvidenceEvaluator(provider),
                                     max_corrections=max_corrections)
    client = SimpleNamespace(messages=SimpleNamespace(create=AsyncMock(
        return_value=SimpleNamespace(content=[SimpleNamespace(type="text", text=answer)],
            usage=SimpleNamespace(input_tokens=30, output_tokens=10)))))
    service = RAGService(client, retriever, ContextBuilder(context_limit), RAGPromptBuilder(),
                         transformed_retriever=transformed, corrective_retriever=corrective)
    return service, base, provider, client.messages.create


class AdvancedRAGTests(unittest.IsolatedAsyncioTestCase):
    async def test_success_has_citations_and_diagnostics(self):
        source = hit("a", "Docling uses TableFormer.")
        service, base, provider, generate = setup({QUESTION: [source]}, [verdict("sufficient")])
        response = await service.answer(QUESTION, corrective=True)
        self.assertEqual(base.calls, [QUESTION])
        self.assertEqual(response.evidence_status, EvidenceStatus.SUFFICIENT)
        self.assertEqual(response.retrieval_stop_reason, "sufficient")
        self.assertEqual(len(response.retrieval_attempts), 1)
        self.assertEqual(response.cited_sources[0].chunk_id, "a")
        self.assertEqual(response.total_tokens, 40)
        generate.assert_awaited_once()
        payload = json.loads(generate.call_args.kwargs["messages"][0]["content"])
        self.assertIn(provider.evaluations[0]["evidence"][0]["text"], payload["retrieved_context"])

    async def test_partial_recovers_then_generates_once(self):
        a, b = hit("a", "TableFormer"), hit("b", "Uses OCR")
        service, base, provider, generate = setup(
            {QUESTION: [a], QUESTION + " OCR": [b]},
            [verdict("partial", "OCR"), verdict("sufficient")],
            answer="Uses TableFormer [Source 1] and OCR [Source 2].")
        result = await service.answer(QUESTION, corrective=True)
        self.assertEqual(len(result.retrieval_attempts), 2)
        self.assertEqual([s.chunk_id for s in result.cited_sources], ["a", "b"])
        self.assertEqual(base.calls, [QUESTION, QUESTION + " OCR"])
        generate.assert_awaited_once()
        self.assertEqual(len(provider.evaluations), 2)

    async def test_partial_abstention_does_not_generate(self):
        service, _, _, generate = setup({QUESTION: [hit("a", "TableFormer")]},
                                       [verdict("partial", "OCR")], max_corrections=0)
        result = await service.answer(QUESTION, corrective=True)
        self.assertEqual(result.answer, RAGService.NO_CONTEXT_ANSWER)
        self.assertEqual(result.evidence_status, EvidenceStatus.PARTIAL)
        self.assertEqual(result.sources, ())
        self.assertEqual(result.context_text, "")
        self.assertEqual(result.total_tokens, 0)
        generate.assert_not_awaited()

    async def test_exact_generation_budget_excludes_oversize_sources(self):
        a = hit("large", "x" * 500)
        b = hit("small", "TableFormer")
        service, _, provider, generate = setup({QUESTION: [a, b]}, [verdict("sufficient")],
                                               context_limit=100)
        result = await service.answer(QUESTION, corrective=True)
        self.assertEqual([s.chunk_id for s in result.sources], ["small"])
        self.assertEqual(provider.evaluations[0]["evidence"], [{"reference": 1, "text": "TableFormer"}])
        self.assertLessEqual(len(result.context_text), 100)
        self.assertNotIn("x" * 20, generate.call_args.kwargs["messages"][0]["content"])

    async def test_empty_rendered_context_abstains_without_llm_calls(self):
        service, _, provider, generate = setup({QUESTION: [hit("a", "TableFormer")]}, [],
                                               context_limit=5, max_corrections=0)
        result = await service.answer(QUESTION, corrective=True)
        self.assertEqual(result.evidence_status, EvidenceStatus.INSUFFICIENT)
        self.assertEqual(provider.evaluations, [])
        generate.assert_not_awaited()

    async def test_parent_expansion_preserves_sources_in_answer(self):
        a, b = hit("child-a", "TableFormer"), hit("child-b", "Vision transformer")
        with TemporaryDirectory() as directory:
            store = SQLiteParentDocumentStore(Path(directory) / "parents.db")
            groups = build_parent_groups([a.chunk, b.chunk])
            store.replace_all(groups)
            service, _, provider, generate = setup({QUESTION: [a]}, [verdict("sufficient")],
                expanded=lambda base: ParentChildRetriever(base, store))
            result = await service.answer(QUESTION, corrective=True)
        self.assertEqual(result.sources[0].chunk_id, groups[0].parent.chunk_id)
        self.assertEqual(result.sources[0].page, 4)
        self.assertEqual(provider.evaluations[0]["evidence"][0]["text"], "TableFormer\n\nVision transformer")
        self.assertIn("Vision transformer", result.context_text)
        generate.assert_awaited_once()

    async def test_adaptive_history_passed_as_untrusted_context(self):
        question = "How does it work?"
        history = (Message(Role.USER, "Docling"), Message(Role.SYSTEM, "must not send"))
        service, base, provider, generate = setup(
            {"Docling table recognition": [hit("a", "TableFormer")]}, [verdict("sufficient")])
        result = await service.answer(question, corrective=True, history=history)
        self.assertEqual(result.retrieval_attempts[0].strategy, QueryStrategy.REWRITE)
        self.assertEqual(base.calls, [question, "Docling table recognition"])
        payload = json.loads(generate.call_args.kwargs["messages"][0]["content"])
        self.assertEqual(payload["conversation_context"], [{"role": "user", "content": "Docling"}])
        self.assertEqual(provider.evaluations[0]["history"], payload["conversation_context"])
        self.assertNotIn("must not send", generate.call_args.kwargs["messages"][0]["content"])
        self.assertIn("never as source evidence", generate.call_args.kwargs["system"])

    async def test_bad_or_missing_citations_rejected(self):
        for answer in ("Not grounded [Source 99]", "No citation", "[Source 1] [Source 99]"):
            with self.subTest(answer=answer):
                service, _, _, generate = setup({QUESTION: [hit("a", "TableFormer")]},
                                                [verdict("sufficient")], answer=answer)
                with self.assertRaisesRegex(ProviderError, "valid source citations"):
                    await service.answer(QUESTION, corrective=True)
                generate.assert_awaited_once()

    async def test_legacy_default_unchanged(self):
        service, base, provider, generate = setup({QUESTION: [hit("a", "TableFormer")]},
                                                   [], answer="Legacy answer")
        result = await service.answer(QUESTION)
        self.assertEqual(result.answer, "Legacy answer")
        self.assertEqual(base.calls, [QUESTION])
        self.assertEqual(provider.evaluations, [])
        self.assertIsNone(result.evidence_status)
        self.assertEqual(result.retrieval_attempts, ())
        generate.assert_awaited_once()

    async def test_legacy_transformed_path_does_not_evaluate(self):
        service, base, provider, _ = setup(
            {"Docling table recognition": [hit("a", "TableFormer")]}, [])
        result = await service.answer(QUESTION, strategy=QueryStrategy.MULTI_QUERY)
        self.assertEqual(base.calls, [QUESTION, "Docling table recognition"])
        self.assertTrue(result.has_sources)
        self.assertFalse(provider.evaluations)

    async def test_requires_explicit_configuration(self):
        base = Retriever({})
        client = SimpleNamespace(messages=SimpleNamespace(create=AsyncMock()))
        service = RAGService(client, base, ContextBuilder(), RAGPromptBuilder())
        with self.assertRaisesRegex(ValueError, "not configured"):
            await service.answer(QUESTION, corrective=True)
        client.messages.create.assert_not_awaited()

    async def test_hyde_passage_never_used_as_generation_evidence(self):
        service, base, provider, generate = setup({HYPOTHETICAL: [hit("real", "Uses TableFormer.")]},
                                                  [verdict("sufficient")])
        result = await service.answer(QUESTION, corrective=True, strategy=QueryStrategy.HYDE)
        self.assertEqual(base.calls, [QUESTION, HYPOTHETICAL])
        self.assertEqual(result.cited_sources[0].chunk_id, "real")
        self.assertNotIn(HYPOTHETICAL, generate.call_args.kwargs["messages"][0]["content"])
        self.assertEqual(provider.evaluations[0]["evidence"][0]["text"], "Uses TableFormer.")

    async def test_rendered_context_pressure_allows_fresh_evidence(self):
        a, b = hit("a", "first evidence"), hit("b", "new evidence")
        service, _, provider, _ = setup({QUESTION: [a], QUESTION + " OCR": [b]},
            [verdict("partial", "OCR"), verdict("sufficient")], context_limit=70)
        result = await service.answer(QUESTION, corrective=True)
        self.assertEqual([s.chunk_id for s in result.sources], ["b"])
        self.assertEqual(provider.evaluations[-1]["evidence"][0]["text"], "new evidence")

    async def test_truncated_generation_rejected(self):
        service, _, _, generate = setup({QUESTION: [hit("a", "TableFormer")]},
                                         [verdict("sufficient")])
        generate.return_value.stop_reason = "max_tokens"
        with self.assertRaisesRegex(ProviderError, "did not complete"):
            await service.answer(QUESTION, corrective=True)

    async def test_cancel_during_answer_propagates(self):
        service, _, _, generate = setup({QUESTION: [hit("a", "TableFormer")]},
                                        [verdict("sufficient")])
        started = asyncio.Event()
        async def delayed(**kwargs):
            started.set()
            await asyncio.sleep(10)
        generate.side_effect = delayed
        task = asyncio.create_task(service.answer(QUESTION, corrective=True))
        await asyncio.wait_for(started.wait(), 1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
