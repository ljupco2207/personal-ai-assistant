"""Adapt the existing generation evaluator to combined RAG evaluation."""
from typing import Mapping
from .generation_models import GenerationSample
from .response_quality import ResponseAssessment
from .rag_quality import RAGOutput
from .evaluation_case import EvaluationCase


class RAGGenerationAdapter:
    def __init__(self, evaluator, answerable_by_case: Mapping[str, bool]):
        self.evaluator = evaluator
        self.answerable = dict(answerable_by_case)

    async def assess(self, case: EvaluationCase, output: RAGOutput) -> ResponseAssessment:
        result = await self.evaluator.evaluate(GenerationSample(query=case.input, context=output.context, answer=output.answer, expected_answer=case.expected_output, is_answerable=self.answerable[case.id], available_source_ids=output.available_source_ids))
        names = ('correctness', 'faithfulness', 'relevance', 'completeness', 'citation_support')
        scores = {name: getattr(result.judge, name).score if getattr(result.judge, name) is not None else None for name in names}
        scores['citation_validity'] = result.deterministic.citation_validity
        scores['correct_abstention'] = float(result.correct_abstention)
        return ResponseAssessment(scores)
