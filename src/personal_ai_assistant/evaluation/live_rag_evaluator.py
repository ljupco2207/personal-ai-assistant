
from time import perf_counter

from personal_ai_assistant.capstone.exceptions import ProviderError
from personal_ai_assistant.evaluation.advanced_retrieval_evaluator import CORRECTIVE_FAILURE_REASONS

from personal_ai_assistant.rag.query_transformation import QueryStrategy

from personal_ai_assistant.rag.rag_service import (
    RAGService,
)
from personal_ai_assistant.evaluation.evaluation_dataset import (
    EvaluationSample,
)
from personal_ai_assistant.evaluation.generation_models import (
    GenerationSample,
    GenerationEvaluationResult,
)
from personal_ai_assistant.evaluation.generation_evaluator import (
    GenerationEvaluator,
)


class LiveRAGEvaluator:

    def __init__(
        self,
        rag_service: RAGService,
        generation_evaluator: GenerationEvaluator
    ) -> None:

        self._rag_service = rag_service
        self._generation_evaluator = generation_evaluator

    async def evaluate(
        self,
        sample: EvaluationSample,
        k: int = 3,
        *,
        strategy: QueryStrategy | None = None,
        corrective: bool = False
    ) -> GenerationEvaluationResult:

        if k <= 0:
            raise ValueError("k must be positive")

        start = perf_counter()

        options = {}
        if strategy is not None:
            options["strategy"] = strategy
        if corrective:
            options["corrective"] = True
        response = await self._rag_service.answer(
            query=sample.query,
            k=k,
            **options
        )

        if corrective and response.retrieval_stop_reason in CORRECTIVE_FAILURE_REASONS:
            raise ProviderError("Corrective retrieval did not complete")

        latency_ms = (
            perf_counter() - start
        ) * 1000

        generation_sample = GenerationSample(
            query=sample.query,
            context=response.context_text,
            answer=response.answer,
            expected_answer=sample.expected_answer,
            is_answerable=sample.is_answerable,
            available_source_ids=tuple(
                source.source_id
                for source in response.sources
            ),
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            latency_ms=latency_ms
        )

        return await self._generation_evaluator.evaluate(
            generation_sample
        )
