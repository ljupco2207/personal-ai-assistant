"""Combined retrieval and generation evaluation, without rerunning retrieval."""
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Mapping, Protocol
from .retrieval_metrics import calculate_metrics
from .response_quality import ResponseAssessment, validate_score
from .evaluation_core import EvaluationResult
from .evaluation_case import EvaluationCase


class FailureType(str, Enum):
    SUCCESS = 'success'
    RETRIEVAL = 'retrieval_failure'
    GENERATION = 'generation_failure'
    COMBINED = 'combined_failure'


@dataclass(frozen=True)
class RAGOutput:
    retrieved_ids: tuple[str, ...]
    context: str
    answer: str
    available_source_ids: tuple[int, ...] = ()


class RAGJudge(Protocol):
    async def assess(self, case: EvaluationCase, output: RAGOutput) -> ResponseAssessment: ...


@dataclass(frozen=True)
class RAGQualityReport:
    retrieval: Mapping[str, float | None]
    generation: Mapping[str, float | None]
    retrieval_failures: tuple[str, ...]
    generation_failures: tuple[str, ...]

    @property
    def failure_type(self) -> FailureType:
        if self.retrieval_failures and self.generation_failures:
            return FailureType.COMBINED
        if self.retrieval_failures:
            return FailureType.RETRIEVAL
        if self.generation_failures:
            return FailureType.GENERATION
        return FailureType.SUCCESS

    @property
    def passed(self) -> bool:
        return self.failure_type == FailureType.SUCCESS


def retrieval_scores(ids: tuple[str, ...], relevance: Mapping[str, int], k: int) -> dict[str, float | None]:
    if type(k) is not int or k <= 0:
        raise ValueError('k must be a positive integer')
    if any(not isinstance(key, str) or not key or type(grade) is not int or not 0 <= grade <= 3 for key, grade in relevance.items()):
        raise ValueError('Relevance grades must be integers from 0 to 3')
    if any(not isinstance(i, str) or not i for i in ids):
        raise ValueError('Invalid document ID')
    if not any(relevance.values()):
        return dict.fromkeys(('precision', 'recall', 'f1', 'hit', 'reciprocal_rank', 'average_precision', 'ndcg')) | {'empty_retrieval': float(not ids)}
    m = calculate_metrics(list(ids), dict(relevance), k)
    f1 = 2*m.precision*m.recall/(m.precision+m.recall) if m.precision+m.recall else 0.0
    return dict(vars(m)) | {'f1': f1, 'empty_retrieval': float(not ids)}


class RAGQualityEvaluator:
    name = 'rag_quality'

    def __init__(self, judge: RAGJudge, relevance_by_case: Mapping[str, Mapping[str, int]], retrieval_thresholds: Mapping[str, float], generation_thresholds: Mapping[str, float], k: int = 5):
        if type(k) is not int or k <= 0:
            raise ValueError('k must be a positive integer')
        for thresholds in (retrieval_thresholds, generation_thresholds):
            if not thresholds:
                raise ValueError('Both stages require thresholds')
            for key, value in thresholds.items():
                if not isinstance(key, str) or not key.strip():
                    raise ValueError('Invalid metric name')
                validate_score(value)
        self.judge = judge
        self.relevance = {key: dict(value) for key, value in relevance_by_case.items()}
        self.retrieval_thresholds = dict(retrieval_thresholds)
        self.generation_thresholds = dict(generation_thresholds)
        self.k = k

    @staticmethod
    def _failures(scores, thresholds):
        failures = []
        for name, minimum in thresholds.items():
            score = scores.get(name)
            if score is not None:
                validate_score(score)
            if score is None or score < minimum:
                failures.append(name)
        return tuple(failures)

    async def assess(self, case: EvaluationCase, output: RAGOutput) -> RAGQualityReport:
        retrieval = retrieval_scores(output.retrieved_ids, self.relevance[case.id], self.k)
        assessment = await self.judge.assess(case, output)
        if not isinstance(assessment, ResponseAssessment):
            raise TypeError('Invalid judge response')
        generation = dict(assessment.scores) | {'claim_support': assessment.claim_support}
        return RAGQualityReport(MappingProxyType(retrieval), MappingProxyType(generation), self._failures(retrieval, self.retrieval_thresholds), self._failures(generation, self.generation_thresholds))

    async def evaluate(self, case: EvaluationCase, output: RAGOutput) -> EvaluationResult:
        report = await self.assess(case, output)
        values = [scores.get(name) or 0.0 for scores, thresholds in ((report.retrieval, self.retrieval_thresholds), (report.generation, self.generation_thresholds)) for name in thresholds]
        return EvaluationResult(self.name, sum(values)/len(values), f'{report.failure_type.value}; retrieval={report.retrieval_failures}; generation={report.generation_failures}', report.passed)
