"""Provider-neutral, offline-testable behavioral evaluation."""
from dataclasses import dataclass
from typing import Protocol, Callable, Awaitable, Any
import math

@dataclass(frozen=True)
class EvaluationCase:
    id: str
    request: str
    expected: Any = None
    category: str = 'general'

@dataclass(frozen=True)
class EvaluationDataset:
    cases: tuple[EvaluationCase, ...]
    version: str = '1'
    def __post_init__(self):
        if not self.cases or len({c.id for c in self.cases}) != len(self.cases):
            raise ValueError('Dataset must be nonempty with unique IDs')

@dataclass(frozen=True)
class EvaluationResult:
    evaluator: str
    score: float
    explanation: str = ''
    passed: bool = True
    def __post_init__(self):
        if not math.isfinite(self.score) or not 0 <= self.score <= 1:
            raise ValueError('Invalid score')

class Evaluator(Protocol):
    name: str
    async def evaluate(self, case: EvaluationCase, output: Any) -> EvaluationResult: ...

class DeterministicEvaluator:
    def __init__(self, name: str, check: Callable[[EvaluationCase, Any], bool]):
        self.name, self.check = name, check
    async def evaluate(self, case, output):
        passed = self.check(case, output)
        if type(passed) is not bool:
            raise ValueError('Check must return bool')
        return EvaluationResult(self.name, float(passed), passed=passed)

class ReferenceEvaluator(DeterministicEvaluator):
    def __init__(self, name='reference'):
        super().__init__(name, lambda case, output: case.expected == output)

class LLMJudgeEvaluator:
    def __init__(self, judge: Callable[[EvaluationCase, Any], Awaitable[EvaluationResult]], name='judge'):
        self.name, self.judge = name, judge
    async def evaluate(self, case, output):
        result = await self.judge(case, output)
        if not isinstance(result, EvaluationResult) or result.evaluator != self.name:
            raise ValueError('Invalid judge result')
        return result

@dataclass(frozen=True)
class CaseReport:
    case_id: str
    category: str
    results: tuple[EvaluationResult, ...]
    errors: tuple[str, ...] = ()

@dataclass(frozen=True)
class EvaluationReport:
    cases: tuple[CaseReport, ...]
    dataset_version: str
    @property
    def mean_score(self):
        scores = [r.score for c in self.cases for r in c.results]
        return sum(scores)/len(scores) if scores else None

class EvaluationRunner:
    def __init__(self, evaluators: tuple[Evaluator, ...]):
        self.evaluators = tuple(evaluators)
        if not self.evaluators or len({e.name for e in self.evaluators}) != len(self.evaluators):
            raise ValueError('Unique evaluators required')
    async def run(self, dataset, execute):
        reports = []
        for case in dataset.cases:
            results, errors = [], []
            try:
                output = await execute(case)
            except Exception:
                errors.append('execution_failed')
            else:
                for evaluator in self.evaluators:
                    try:
                        result = await evaluator.evaluate(case, output)
                        if not isinstance(result, EvaluationResult) or result.evaluator != evaluator.name:
                            raise ValueError('Invalid evaluator result')
                        results.append(result)
                    except Exception:
                        errors.append(evaluator.name + ':evaluation_failed')
            reports.append(CaseReport(case.id, case.category, tuple(results), tuple(errors)))
        return EvaluationReport(tuple(reports), dataset.version)
