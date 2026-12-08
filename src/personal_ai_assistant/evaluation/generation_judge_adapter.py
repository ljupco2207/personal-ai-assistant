"""Reuse the existing generation judge without introducing another provider client."""
from typing import Callable
from .generation_models import GenerationSample
from .response_quality import ResponseAssessment
from .evaluation_case import EvaluationCase
from .execution_protocol import ExecutionOutput


class GenerationJudgeAdapter:
    def __init__(self, judge, context_for: Callable[[EvaluationCase], str]):
        self.judge = judge
        self.context_for = context_for

    async def assess(self, case: EvaluationCase, output: ExecutionOutput) -> ResponseAssessment:
        result = await self.judge.evaluate(GenerationSample(
            query=case.input, context=self.context_for(case), answer=output.text,
            expected_answer=case.expected_output))
        names = ('correctness', 'faithfulness', 'relevance', 'completeness', 'citation_support')
        return ResponseAssessment({name: getattr(result, name).score if getattr(result, name) is not None else None for name in names})
