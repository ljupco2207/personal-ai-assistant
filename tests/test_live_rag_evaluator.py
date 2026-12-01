
from unittest.mock import AsyncMock, Mock

import pytest

from personal_ai_assistant.evaluation.evaluation_dataset import (
    EvaluationSample,
)
from personal_ai_assistant.evaluation.live_rag_evaluator import (
    LiveRAGEvaluator,
)
from personal_ai_assistant.rag.rag_response import (
    RAGResponse,
)


class TestLiveRAGEvaluator:

    @pytest.mark.asyncio
    async def test_evaluate(self):

        source = Mock()
        source.source_id = 1

        response = RAGResponse(
            answer="RAG retrieves external knowledge [Source 1].",
            sources=(source,),
            cited_sources=(source,),
            invalid_citation_ids=(),
            input_tokens=200,
            output_tokens=50,
            context_text=(
                "[Source 1]\n"
                "RAG retrieves external knowledge."
            ),
        )

        rag_service = Mock()

        rag_service.answer = AsyncMock(
            return_value=response
        )

        expected_result = Mock()

        generation_evaluator = Mock()

        generation_evaluator.evaluate = AsyncMock(
            return_value=expected_result
        )

        evaluator = LiveRAGEvaluator(
            rag_service=rag_service,
            generation_evaluator=generation_evaluator,
        )

        sample = EvaluationSample(
            query="What is RAG?",
            relevance={"ai.md": 3},
            expected_answer="RAG retrieves external knowledge.",
        )

        result = await evaluator.evaluate(sample, k=3)

        assert result is expected_result

        rag_service.answer.assert_awaited_once_with(
            query=sample.query,
            k=3,
        )

        generation_evaluator.evaluate.assert_awaited_once()

        captured = (
            generation_evaluator.evaluate
            .await_args.args[0]
        )

        assert captured.query == sample.query
        assert captured.context == response.context_text
        assert captured.answer == response.answer
        assert captured.expected_answer == sample.expected_answer
        assert captured.available_source_ids == (1,)
        assert captured.input_tokens == 200
        assert captured.output_tokens == 50
        assert captured.latency_ms >= 0
        assert captured.is_answerable is True

    @pytest.mark.asyncio
    async def test_unanswerable_query(self):

        response = RAGResponse(
            answer="I don't have enough information.",
            sources=(),
            cited_sources=(),
            invalid_citation_ids=(),
        )

        rag_service = Mock()

        rag_service.answer = AsyncMock(
            return_value=response
        )

        generation_evaluator = Mock()
        generation_evaluator.evaluate = AsyncMock()

        evaluator = LiveRAGEvaluator(
            rag_service=rag_service,
            generation_evaluator=generation_evaluator,
        )

        sample = EvaluationSample(
            query="What is Kubernetes?",
            relevance={},
        )

        await evaluator.evaluate(sample)

        captured = (
            generation_evaluator.evaluate
            .await_args.args[0]
        )

        assert captured.is_answerable is False
        assert captured.context == ""
        assert captured.available_source_ids == ()
        assert captured.input_tokens == 0
        assert captured.output_tokens == 0

    @pytest.mark.asyncio
    @pytest.mark.parametrize("k", [0, -1])
    async def test_invalid_k(self, k):

        rag_service = Mock()
        rag_service.answer = AsyncMock()

        evaluator = LiveRAGEvaluator(
            rag_service=rag_service,
            generation_evaluator=Mock(),
        )

        sample = EvaluationSample(
            query="Question",
            relevance={},
        )

        with pytest.raises(ValueError):
            await evaluator.evaluate(sample, k=k)

        rag_service.answer.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_rag_failure_propagates(self):

        rag_service = Mock()

        rag_service.answer = AsyncMock(
            side_effect=RuntimeError("Generation failed")
        )

        generation_evaluator = Mock()
        generation_evaluator.evaluate = AsyncMock()

        evaluator = LiveRAGEvaluator(
            rag_service=rag_service,
            generation_evaluator=generation_evaluator,
        )

        sample = EvaluationSample(
            query="Question",
            relevance={"ai.md": 3},
        )

        with pytest.raises(
            RuntimeError,
            match="Generation failed",
        ):
            await evaluator.evaluate(sample)

        generation_evaluator.evaluate.assert_not_awaited()
