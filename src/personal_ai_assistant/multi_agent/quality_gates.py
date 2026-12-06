from dataclasses import dataclass
import math
from .evaluation import EvaluationReport

@dataclass(frozen=True)
class QualityGateResult:
    passed: bool
    violations: tuple[str, ...]

@dataclass(frozen=True)
class QualityGate:
    minimum_score: float = .9
    required_evaluators: frozenset[str] = frozenset({'reference'})
    def __post_init__(self):
        if not math.isfinite(self.minimum_score) or not 0 <= self.minimum_score <= 1:
            raise ValueError('Invalid threshold')
    def evaluate(self, report: EvaluationReport):
        violations = []
        if not report.cases or report.mean_score is None or report.mean_score < self.minimum_score:
            violations.append('quality_below_threshold_or_missing')
        for case in report.cases:
            if case.errors:
                violations.append(case.case_id + ':evaluation_error')
            for name in self.required_evaluators:
                matches = [r for r in case.results if r.evaluator == name]
                if len(matches) != 1 or not matches[0].passed:
                    violations.append(case.case_id + ':' + name + ':required_check_failed')
        return QualityGateResult(not violations, tuple(violations))
