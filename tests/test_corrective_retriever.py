import asyncio
import json
import unittest

from personal_ai_assistant.rag.adaptive_query_router import AdaptiveQueryRouter
from personal_ai_assistant.rag.corrective_retriever import CorrectiveRetriever
from personal_ai_assistant.rag.document import DocumentChunk
from personal_ai_assistant.rag.evidence_evaluator import (
    EvidenceAssessment, EvidenceEvaluator, EvidenceStatus,
)
from personal_ai_assistant.rag.query_transformation import (
    GeneratedQueries, QueryStrategy, QueryTransformer,
)
from personal_ai_assistant.rag.transformed_retriever import TransformedRetriever
from personal_ai_assistant.rag.vector_store import SearchResult

QUESTION = 'How does Docling work?'
TARGET = QUESTION + ' OCR'
EXPANDED = 'Docling recognition pipeline'


def hit(key, text, tokens=10, score=.8):
    return SearchResult(DocumentChunk(key, 'doc', 'report.pdf', text, 0, tokens, page=4), score)


def assessment(status, *gaps):
    return EvidenceAssessment(status=status, reason='test assessment', missing_information=list(gaps))


class Provider:
    def __init__(self, answers, *, generated=(EXPANDED,), fail=False, delay=0):
        self.answers = iter(answers)
        self.generated = generated
        self.evaluated = []
        self.transforms = 0
        self.fail = fail
        self.delay = delay

    async def generate_structured(self, messages, response_model):
        if response_model is GeneratedQueries:
            self.transforms += 1
            return response_model(queries=list(self.generated))
        assert response_model is EvidenceAssessment
        self.evaluated.append(json.loads(messages[-1].content))
        await asyncio.sleep(self.delay)
        if self.fail:
            raise RuntimeError('private evaluation')
        return next(self.answers)


class StoreRetriever:
    def __init__(self, results):
        self.results = results
        self.calls = []

    def retrieve(self, query, k=5):
        self.calls.append(query)
        results = self.results.get(query, [])
        if isinstance(results, Exception):
            raise results
        return results[:k]


def setup(results, answers, *, generated=(EXPANDED,), fail=False, delay=0,
          timeout=10, **options):
    provider = Provider(answers, generated=generated, fail=fail, delay=delay)
    base = StoreRetriever(results)
    transformed = TransformedRetriever(base, QueryTransformer(provider), dense_retriever=base)
    engine = CorrectiveRetriever(AdaptiveQueryRouter(), transformed,
                                EvidenceEvaluator(provider, timeout=timeout), **options)
    return engine, base, provider


class CorrectiveRetrieverTests(unittest.IsolatedAsyncioTestCase):
    async def test_sufficient_stops_after_initial_round(self):
        original = hit('a', 'TableFormer')
        engine, base, provider = setup({QUESTION: [original]}, [assessment('sufficient')])
        result = await engine.retrieve(QUESTION)
        self.assertTrue(result.is_sufficient)
        self.assertEqual(result.results, (original,))
        self.assertEqual(result.stop_reason, 'sufficient')
        self.assertEqual(base.calls, [QUESTION])
        self.assertEqual(len(provider.evaluated), 1)
        self.assertEqual(result.attempts[0].search_count, 1)

    async def test_partial_recovers_and_accumulates_original_sources(self):
        first, second = hit('a', 'TableFormer', score=.03), hit('b', 'OCR')
        engine, base, provider = setup({QUESTION: [first], TARGET: [first, second]},
                                       [assessment('partial', 'OCR'), assessment('sufficient')])
        result = await engine.retrieve(QUESTION)
        self.assertTrue(result.is_sufficient)
        self.assertEqual(result.results, (first, second))
        self.assertEqual(base.calls, [QUESTION, TARGET])
        self.assertEqual(provider.evaluated[-1]['query'], QUESTION)
        self.assertEqual([e['text'] for e in provider.evaluated[-1]['evidence']],
                         ['TableFormer', 'OCR'])
        self.assertEqual([a.status for a in result.attempts],
                         [EvidenceStatus.PARTIAL, EvidenceStatus.SUFFICIENT])

    async def test_empty_recovers_via_unused_multi_query(self):
        source = hit('a', 'Relevant source')
        engine, base, provider = setup({EXPANDED: [source]}, [assessment('sufficient')])
        result = await engine.retrieve(QUESTION)
        self.assertTrue(result.is_sufficient)
        self.assertEqual(base.calls, [QUESTION, EXPANDED])
        self.assertEqual(len(provider.evaluated), 1)
        self.assertEqual(result.attempts[0].status, EvidenceStatus.INSUFFICIENT)

    async def test_duplicate_queries_and_unchanged_evidence_are_not_repeated(self):
        a = hit('a', 'same source')
        engine, base, provider = setup({QUESTION: [a], TARGET: [a], EXPANDED: [a]},
                                       [assessment('partial', 'OCR')])
        result = await engine.retrieve(QUESTION)
        self.assertFalse(result.is_sufficient)
        self.assertEqual(result.results, ())
        self.assertEqual(base.calls, [QUESTION, TARGET, EXPANDED])
        self.assertEqual(len(provider.evaluated), 1)
        self.assertEqual(len(result.attempts), 3)
        self.assertFalse(result.attempts[-1].new_evidence)

    async def test_all_empty_abstains_without_evaluation(self):
        engine, base, provider = setup({}, [], generated=(QUESTION,))
        result = await engine.retrieve(QUESTION)
        self.assertEqual(result.results, ())
        self.assertEqual(result.stop_reason, 'no_unused_query')
        self.assertEqual(base.calls, [QUESTION])
        self.assertEqual(provider.evaluated, [])

    async def test_budgets_evaluated_window_matches_returned_window(self):
        a, b, c = hit('a', 'first', 4), hit('b', 'second', 4), hit('c', 'new', 4)
        engine, _, provider = setup({QUESTION: [a, b], TARGET: [c]},
                                   [assessment('partial', 'OCR'), assessment('sufficient')],
                                   max_context_tokens=8, max_context_characters=12)
        result = await engine.retrieve(QUESTION, k=2)
        self.assertEqual(result.results, (c, a))
        self.assertEqual(result.attempts[-1].source_tokens, 8)
        self.assertEqual([x['text'] for x in provider.evaluated[-1]['evidence']],
                         [r.chunk.text for r in result.results])

    async def test_over_budget_sources_are_not_sent_to_provider(self):
        engine, _, provider = setup({QUESTION: [hit('a', 'too large', 100)]}, [],
                                   max_context_tokens=10, max_corrections=0)
        result = await engine.retrieve(QUESTION)
        self.assertFalse(result.is_sufficient)
        self.assertEqual(provider.evaluated, [])

    async def test_retrieval_failure_abstains(self):
        engine, _, provider = setup({QUESTION: RuntimeError('private source')}, [])
        with self.assertLogs('personal_ai_assistant.rag.corrective_retriever', level='WARNING') as logs:
            result = await engine.retrieve(QUESTION)
        self.assertEqual(result.stop_reason, 'retrieval_failed')
        self.assertEqual(result.results, ())
        self.assertNotIn('private source', ' '.join(logs.output))
        self.assertEqual(provider.evaluated, [])

    async def test_evaluation_failure_stops(self):
        engine, base, _ = setup({QUESTION: [hit('a', 'TableFormer')]}, [], fail=True)
        result = await engine.retrieve(QUESTION)
        self.assertEqual(result.stop_reason, 'evaluation_failed')
        self.assertEqual(result.results, ())
        self.assertEqual(base.calls, [QUESTION])

    async def test_evaluation_timeout_stops(self):
        engine, base, _ = setup({QUESTION: [hit('a', 'TableFormer')]}, [], delay=1, timeout=.01)
        result = await engine.retrieve(QUESTION)
        self.assertEqual(result.stop_reason, 'evaluation_timeout')
        self.assertEqual(base.calls, [QUESTION])

    async def test_cancel_preserved(self):
        engine, _, provider = setup({QUESTION: [hit('a', 'TableFormer')]}, [], delay=10)
        task = asyncio.create_task(engine.retrieve(QUESTION))
        for _ in range(100):
            if provider.evaluated:
                break
            await asyncio.sleep(.001)
        self.assertTrue(provider.evaluated)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task

    async def test_explicit_strategy_and_fanout(self):
        original = hit('a', 'Relevant')
        engine, base, provider = setup({EXPANDED: [original]}, [assessment('sufficient')])
        result = await engine.retrieve(QUESTION, strategy=QueryStrategy.MULTI_QUERY)
        self.assertTrue(result.is_sufficient)
        self.assertEqual(base.calls, [QUESTION, EXPANDED])
        self.assertEqual(result.attempts[0].strategy, QueryStrategy.MULTI_QUERY)
        self.assertEqual(result.attempts[0].search_count, 2)
        self.assertEqual(provider.transforms, 1)

    async def test_exhausts_bounded_rounds(self):
        engine, base, _ = setup({QUESTION: [hit('a', 'A')], TARGET: [hit('b', 'B')],
                                QUESTION + ' layout': [hit('c', 'C')]},
                               [assessment('partial', 'OCR'), assessment('partial', 'layout'),
                                assessment('insufficient', 'other')])
        result = await engine.retrieve(QUESTION)
        self.assertEqual(len(result.attempts), 3)
        self.assertEqual(len(base.calls), 3)
        self.assertEqual(result.stop_reason, 'correction_limit')
        self.assertEqual(result.results, ())

    async def test_invalid_limits(self):
        with self.assertRaises(ValueError):
            setup({}, [], max_corrections=3)
        engine, _, _ = setup({}, [], candidate_k=3)
        with self.assertRaises(ValueError):
            await engine.retrieve(QUESTION, k=4)
