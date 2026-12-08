from dataclasses import dataclass
from .evaluation_core import EvaluationReport

@dataclass(frozen=True)
class ReportSummary:
    total: int
    passed: int
    failed: int
    errored: int
    mean_score: float | None

    @property
    def pass_rate(self):
        return self.passed / self.total if self.total else None

    @classmethod
    def from_report(cls, report: EvaluationReport):
        errored = sum(bool(c.errors) or not c.results for c in report.cases)
        passed = sum(not c.errors and bool(c.results) and all(r.passed for r in c.results) for c in report.cases)
        total = len(report.cases)
        return cls(total, passed, total - passed - errored, errored, report.mean_score)
