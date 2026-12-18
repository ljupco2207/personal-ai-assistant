import unittest

from personal_ai_assistant.evaluation.advanced_retrieval_evaluator import (
    AdvancedRetrievalEvaluator, RetrievalOutcome,
)
from personal_ai_assistant.evaluation.document_benchmark import (
    DocumentBenchmark, DocumentBenchmarkCase, EvidenceLabel,
)
from personal_ai_assistant.rag.document import DocumentChunk
from personal_ai_assistant.rag.vector_store import SearchResult


def hit(key, page, text, *, document_id='doc', tokens=10):
    return SearchResult(DocumentChunk(key, document_id, 'report.pdf', text, 0, tokens, page=page), .8)


def dataset():
    return DocumentBenchmark('demo', (
        DocumentBenchmarkCase('Q', 'factual', 'A', (
            EvidenceLabel(3, 3, ('tableformer',)), EvidenceLabel(4, 1, ('tableformer',)))),
        DocumentBenchmarkCase('Unanswerable', 'unanswerable', None),
    ))


class AdvancedRetrievalEvaluatorTests(unittest.IsolatedAsyncioTestCase):
    async def test_metrics_use_evidence_ids_and_fixed_k(self):
        async def retrieve(query, k):
            if query == 'Q':
                return RetrievalOutcome((hit('x', 3, 'irrelevant'), hit('a', 3, 'TableFormer'),
                                         hit('duplicate', 3, 'TableFormer'), hit('b', 4, 'TableFormer')))
            return RetrievalOutcome(())
        report = await AdvancedRetrievalEvaluator('retriever', retrieve, document_id='doc').evaluate(dataset(), k=4)
        metrics = report.average_metrics
        self.assertAlmostEqual(metrics.precision, .5)
        self.assertAlmostEqual(metrics.recall, 1)
        self.assertAlmostEqual(metrics.reciprocal_rank, .5)
        self.assertLess(metrics.ndcg, 1)
        self.assertEqual(report.results[0].retrieved_ids,
                         ('unlabeled:x', 'page:3', 'page:3', 'page:4'))
        self.assertEqual(report.average_source_tokens, 20)
        self.assertEqual(report.empty_retrieval_rate, 1)
        self.assertIsNone(report.gate_accuracy)

    async def test_corrective_gate_decisions(self):
        async def retrieve(query, k):
            return (RetrievalOutcome((hit('a', 3, 'TableFormer'),), True, 'sufficient', 1, 1)
                    if query == 'Q' else RetrievalOutcome((), False, 'correction_limit', 3, 5))
        report = await AdvancedRetrievalEvaluator('corrective', retrieve, document_id='doc').evaluate(dataset())
        self.assertEqual(report.gate_accuracy, 1)
        self.assertEqual(report.false_abstentions, 0)
        self.assertEqual(report.false_acceptances, 0)
        self.assertEqual(report.results[1].rounds, 3)
        self.assertIsNone(report.results[1].metrics)
        self.assertGreaterEqual(report.p95_latency_ms, 0)

    async def test_gate_false_acceptance_and_false_abstention(self):
        async def retrieve(query, k):
            return (RetrievalOutcome((), False, 'correction_limit') if query == 'Q'
                    else RetrievalOutcome((hit('a', 3, 'irrelevant'),), True, 'sufficient'))
        report = await AdvancedRetrievalEvaluator('corrective', retrieve, document_id='doc').evaluate(dataset())
        self.assertEqual(report.gate_accuracy, 0)
        self.assertEqual(report.false_abstentions, 1)
        self.assertEqual(report.false_acceptances, 1)
        self.assertEqual(report.average_metrics.recall, 0)

    async def test_failures_not_rewarded_as_correct_abstention(self):
        async def retrieve(query, k):
            return RetrievalOutcome((), False, 'evaluation_timeout', failed=True)
        report = await AdvancedRetrievalEvaluator('corrective', retrieve, document_id='doc').evaluate(dataset())
        self.assertEqual(report.gate_accuracy, 0)
        self.assertEqual(report.failed_queries, 2)
        self.assertEqual(report.false_abstentions, 0)

    async def test_scope_violation_raises(self):
        async def retrieve(query, k):
            return RetrievalOutcome((hit('a', 3, 'TableFormer', document_id='another'),))
        with self.assertRaisesRegex(ValueError, 'Unexpected document'):
            await AdvancedRetrievalEvaluator('retriever', retrieve, document_id='doc').evaluate(dataset())

    async def test_k_validation(self):
        async def retrieve(query, k):
            self.fail('Invalid k must not execute retrieval')
        with self.assertRaises(ValueError):
            await AdvancedRetrievalEvaluator('retriever', retrieve, document_id='doc').evaluate(dataset(), k=0)

    def test_inconsistent_outcome_rejected(self):
        with self.assertRaises(ValueError):
            RetrievalOutcome((), True)
        with self.assertRaises(ValueError):
            RetrievalOutcome((hit('a', 3, 'TableFormer'),), False)

    async def test_demo_report_uses_same_context_budget_and_serializes(self):
        import json
        from contextlib import redirect_stdout
        from io import StringIO
        from pathlib import Path
        from runpy import run_path

        # Load the standalone example without relying on pytest adding the
        # repository root to sys.path. The example main is not executed.
        demo = run_path(str(Path(__file__).resolve().parents[1] /
                            "examples" / "advanced_rag_benchmark_demo.py"))
        local_configuration = demo["local_configuration"]
        retrieval_benchmarks = demo["retrieval_benchmarks"]
        from personal_ai_assistant.rag.context_builder import ContextBuilder

        class Retriever:
            def retrieve(self, query, k):
                if query == 'Q':
                    return [hit('huge', 3, 'TableFormer ' * 100),
                            hit('small', 4, 'TableFormer')]
                return []
        configured = local_configuration(Retriever(), ContextBuilder(100))
        with redirect_stdout(StringIO()):
            reports = await retrieval_benchmarks([('demo', configured)], dataset(), 'doc', 5)
        self.assertEqual(reports[0]['cases'][0]['retrieved_ids'], ('page:4',))
        self.assertEqual(reports[0]['mean_source_tokens'], 5)
        self.assertEqual(json.loads(json.dumps(reports))[0]['configuration'], 'demo')
