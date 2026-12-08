"""Typed facade over the existing asynchronous evaluation engine."""
from .evaluation_core import EvaluationRunner as CoreRunner, Evaluator, EvaluationReport
from .evaluation_suite import EvaluationSuite
from .execution_protocol import EvaluationTarget, ExecutionOutput

class EvaluationRunner:
    def __init__(self, evaluators: tuple[Evaluator, ...]):
        self._runner = CoreRunner(evaluators)

    async def run(self, suite: EvaluationSuite, target: EvaluationTarget) -> EvaluationReport:
        async def execute(case):
            output = await target(case)
            if not isinstance(output, ExecutionOutput):
                raise TypeError('Target must return ExecutionOutput')
            return output
        return await self._runner.run(suite, execute)
