"""Response metrics and evidence judgments; acceptance remains application policy."""
from dataclasses import dataclass
from enum import Enum
from math import isfinite
from typing import Mapping, Protocol
from .evaluation_core import EvaluationResult
from .evaluation_case import EvaluationCase
from .execution_protocol import ExecutionOutput


def validate_score(value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or not 0 <= value <= 1:
        raise ValueError('Score must be a finite number between zero and one')


class ClaimStatus(str, Enum):
    SUPPORTED = 'supported'
    CONTRADICTED = 'contradicted'
    UNVERIFIABLE = 'unverifiable'


@dataclass(frozen=True)
class ClaimAssessment:
    claim: str
    status: ClaimStatus
    evidence: str = ''

    def __post_init__(self):
        if not self.claim.strip() or not isinstance(self.status, ClaimStatus):
            raise ValueError('Invalid claim assessment')
        if self.status != ClaimStatus.UNVERIFIABLE and not self.evidence.strip():
            raise ValueError('Supported or contradicted claims require evidence')


@dataclass(frozen=True)
class ResponseAssessment:
    scores: Mapping[str, float | None]
    claims: tuple[ClaimAssessment, ...] = ()

    def __post_init__(self):
        for name, score in self.scores.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError('Invalid metric name')
            if score is not None:
                validate_score(score)
        if any(not isinstance(c, ClaimAssessment) for c in self.claims):
            raise ValueError('Invalid claims')

    @property
    def claim_support(self) -> float | None:
        return sum(c.status == ClaimStatus.SUPPORTED for c in self.claims) / len(self.claims) if self.claims else None

    @property
    def unsupported_claims(self) -> tuple[ClaimAssessment, ...]:
        return tuple(c for c in self.claims if c.status != ClaimStatus.SUPPORTED)


class ResponseJudge(Protocol):
    async def assess(self, case: EvaluationCase, output: ExecutionOutput) -> ResponseAssessment: ...


class ResponseQualityEvaluator:
    """Adapt a judge to the existing runner; missing mandatory metrics fail closed."""
    name = 'response_quality'

    def __init__(self, judge: ResponseJudge, thresholds: Mapping[str, float]):
        if not thresholds:
            raise ValueError('At least one threshold is required')
        for key, value in thresholds.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError('Invalid metric name')
            validate_score(value)
        self.judge = judge
        self.thresholds = dict(thresholds)

    async def assess(self, case: EvaluationCase, output: ExecutionOutput) -> ResponseAssessment:
        result = await self.judge.assess(case, output)
        if not isinstance(result, ResponseAssessment):
            raise TypeError('Invalid judge response')
        return result

    async def evaluate(self, case: EvaluationCase, output: ExecutionOutput) -> EvaluationResult:
        assessment = await self.assess(case, output)
        scores = dict(assessment.scores)
        scores['claim_support'] = assessment.claim_support
        failures = []
        values = []
        for metric, threshold in self.thresholds.items():
            score = scores.get(metric)
            if score is not None:
                validate_score(score)
            if score is None or score < threshold:
                failures.append(metric)
            values.append(score if score is not None else 0.0)
        return EvaluationResult(self.name, sum(values)/len(values),
                                'Failed metrics: ' + ', '.join(failures) if failures else 'All thresholds met', not failures)
