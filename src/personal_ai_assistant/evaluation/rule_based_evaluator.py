from .evaluation_core import EvaluationResult
from .evaluation_case import EvaluationCase
from .execution_protocol import ExecutionOutput

class ExpectedBehaviorEvaluator:
    name = 'expected_behavior'

    async def evaluate(self, case: EvaluationCase, output: ExecutionOutput) -> EvaluationResult:
        checks = []
        if case.expected_output is not None:
            checks.append(output.text == case.expected_output)
        if case.expected_tool is not None:
            checks.append(case.expected_tool in output.tools)
        if not checks:
            raise ValueError('No deterministic expectations configured')
        passed = all(checks)
        return EvaluationResult(self.name, sum(checks) / len(checks), 'All expectations matched' if passed else 'Expectation mismatch', passed)
