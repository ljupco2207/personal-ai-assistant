
import re

from personal_ai_assistant.evaluation.generation_models import (
    GenerationSample,
    DeterministicMetrics,
    GenerationEvaluationResult,
)
from personal_ai_assistant.evaluation.generation_judge import (
    GenerationJudge,
)


class GenerationEvaluator:

    def __init__(
        self,
        judge: GenerationJudge
    ) -> None:
        self._judge = judge

    async def evaluate(
        self,
        sample: GenerationSample
    ) -> GenerationEvaluationResult:

        deterministic = self.calculate_deterministic_metrics(
            sample
        )

        judge_result = await self._judge.evaluate(sample)

        if not deterministic.has_citations:
            judge_result = judge_result.model_copy(
                update={"citation_support": None}
            )

        correct_abstention = (
            judge_result.abstained
            == (not sample.is_answerable)
        )

        return GenerationEvaluationResult(
            query=sample.query,
            deterministic=deterministic,
            judge=judge_result,
            correct_abstention=correct_abstention
        )

    @staticmethod
    def calculate_deterministic_metrics(
        sample: GenerationSample
    ) -> DeterministicMetrics:

        cited_ids = tuple(
            dict.fromkeys(
                int(match)
                for match in re.findall(
                    r"\[Source\s+([0-9]{1,9})\]",
                    sample.answer,
                    flags=re.IGNORECASE
                )
            )
        )

        available_ids = set(
            sample.available_source_ids
        )

        invalid_ids = tuple(
            source_id
            for source_id in cited_ids
            if source_id not in available_ids
        )

        citation_validity = None

        if cited_ids:
            citation_validity = (
                len(cited_ids) - len(invalid_ids)
            ) / len(cited_ids)

        return DeterministicMetrics(
            cited_source_ids=cited_ids,
            invalid_source_ids=invalid_ids,
            citation_validity=citation_validity,
            has_citations=bool(cited_ids),
            input_tokens=sample.input_tokens,
            output_tokens=sample.output_tokens,
            latency_ms=sample.latency_ms
        )
