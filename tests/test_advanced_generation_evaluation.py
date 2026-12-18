from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock

from personal_ai_assistant.capstone.exceptions import ProviderError
from personal_ai_assistant.evaluation.evaluation_dataset import EvaluationSample
from personal_ai_assistant.evaluation.live_rag_evaluator import LiveRAGEvaluator
from personal_ai_assistant.rag.query_transformation import QueryStrategy
from personal_ai_assistant.rag.rag_response import RAGResponse


class AdvancedGenerationEvaluationTests(unittest.IsolatedAsyncioTestCase):
    async def test_passes_corrective_configuration_and_reference(self):
        response = RAGResponse('Answer [Source 1]', (), (), (), context_text='Source context',
                               input_tokens=20, output_tokens=10, retrieval_stop_reason='sufficient')
        service = SimpleNamespace(answer=AsyncMock(return_value=response))
        generation = SimpleNamespace(evaluate=AsyncMock(return_value='score'))
        evaluator = LiveRAGEvaluator(service, generation)
        sample = EvaluationSample('Q', {'page:3': 3}, expected_answer='A')
        result = await evaluator.evaluate(sample, k=5, strategy=QueryStrategy.MULTI_QUERY, corrective=True)
        self.assertEqual(result, 'score')
        service.answer.assert_awaited_once_with(query='Q', k=5, strategy=QueryStrategy.MULTI_QUERY, corrective=True)
        supplied = generation.evaluate.call_args.args[0]
        self.assertEqual(supplied.expected_answer, 'A')
        self.assertEqual(supplied.context, 'Source context')
        self.assertEqual(supplied.input_tokens, 20)

    async def test_failed_corrective_run_not_scored_as_abstention(self):
        response = RAGResponse('No context', (), (), (), retrieval_stop_reason='evaluation_failed')
        service = SimpleNamespace(answer=AsyncMock(return_value=response))
        generation = SimpleNamespace(evaluate=AsyncMock())
        with self.assertRaises(ProviderError):
            await LiveRAGEvaluator(service, generation).evaluate(EvaluationSample('Q', {}), corrective=True)
        generation.evaluate.assert_not_awaited()

    async def test_legacy_call_still_unchanged(self):
        service = SimpleNamespace(answer=AsyncMock(return_value=RAGResponse('Answer', (), (), ())))
        generation = SimpleNamespace(evaluate=AsyncMock())
        await LiveRAGEvaluator(service, generation).evaluate(EvaluationSample('Q', {}))
        service.answer.assert_awaited_once_with(query='Q', k=3)

    async def test_demo_generation_failure_is_counted_not_rewarded(self):
        import json
        from contextlib import redirect_stdout
        from io import StringIO
        from pathlib import Path
        from runpy import run_path

        # Load the standalone example without relying on pytest adding the
        # repository root to sys.path. The example main is not executed.
        demo = run_path(str(Path(__file__).resolve().parents[1] /
                            "examples" / "advanced_rag_benchmark_demo.py"))
        generation_benchmarks = demo["generation_benchmarks"]
        from personal_ai_assistant.evaluation.benchmark_usage import UsageCountingClient
        from personal_ai_assistant.evaluation.document_benchmark import (
            DocumentBenchmark, DocumentBenchmarkCase, EvidenceLabel,
        )

        score = {"score": 1.0, "explanation": "Supported"}
        response = SimpleNamespace(
            stop_reason="end_turn",
            content=[SimpleNamespace(type="text", text=json.dumps({
                "faithfulness": score, "correctness": score, "relevance": score,
                "completeness": score, "citation_support": score, "abstained": False,
            }))],
            usage=SimpleNamespace(input_tokens=100, output_tokens=30),
        )
        meter = UsageCountingClient(SimpleNamespace(messages=SimpleNamespace(create=AsyncMock(return_value=response))))
        service = SimpleNamespace(answer=AsyncMock(side_effect=[
            RAGResponse("Grounded [Source 1]", (SimpleNamespace(source_id=1),), (), (),
                        input_tokens=10, output_tokens=5, context_text="evidence",
                        retrieval_stop_reason="sufficient"),
            RAGResponse("No context", (), (), (), retrieval_stop_reason="evaluation_timeout"),
        ]))
        benchmark = DocumentBenchmark("test", (
            DocumentBenchmarkCase("Answerable", "factual", "Grounded", (EvidenceLabel(1, 3, ("grounded",)),)),
            DocumentBenchmarkCase("Unanswerable", "unanswerable", None),
        ))
        with redirect_stdout(StringIO()):
            rows = await generation_benchmarks((("corrective", service, True),), benchmark, 5, meter)
        self.assertEqual(rows[0]["scored_count"], 1)
        self.assertEqual(rows[0]["abstention_accuracy_all_cases"], .5)
        self.assertEqual(rows[0]["llm_usage"]["calls_started"], 1)
        self.assertEqual(rows[0]["answer_generation_tokens_scored_cases_only"], 15)
        self.assertEqual(rows[0]["failures"][0]["query"], "Unanswerable")
        json.dumps(rows)
