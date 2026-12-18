"""Async document benchmark reusing the original evaluation metrics and reports."""
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from statistics import mean
from time import perf_counter

from personal_ai_assistant.evaluation.document_benchmark import DocumentBenchmark
from personal_ai_assistant.evaluation.retrieval_evaluator import EvaluationReport, QueryEvaluationResult
from personal_ai_assistant.evaluation.retrieval_metrics import calculate_metrics
from personal_ai_assistant.rag.vector_store import SearchResult

CORRECTIVE_FAILURE_REASONS = frozenset({
    "retrieval_failed", "evaluation_failed", "evaluation_timeout",
    "evidence_budget_exceeded", "context_mismatch",
})


@dataclass(frozen=True)
class RetrievalOutcome:
    results: tuple[SearchResult, ...]
    gate_accepted: bool | None = None
    stop_reason: str | None = None
    rounds: int | None = None
    searches: int | None = None
    failed: bool = False

    def __post_init__(self):
        if self.gate_accepted is not None and type(self.gate_accepted) is not bool:
            raise ValueError('Invalid evidence gate decision')
        if self.gate_accepted is not None and self.gate_accepted != bool(self.results):
            raise ValueError('Evidence gate decision and accepted results disagree')
        if self.failed and self.gate_accepted is True:
            raise ValueError('Failed retrieval cannot accept evidence')


@dataclass(frozen=True)
class AdvancedQueryResult(QueryEvaluationResult):
    source_tokens: int
    gate_accepted: bool | None
    stop_reason: str | None
    rounds: int | None
    searches: int | None
    failed: bool

    @property
    def correct_gate_decision(self) -> bool | None:
        if self.gate_accepted is None:
            return None
        return not self.failed and self.gate_accepted == self.is_answerable


@dataclass(frozen=True)
class AdvancedRetrievalReport(EvaluationReport):
    results: tuple[AdvancedQueryResult, ...]

    @property
    def average_source_tokens(self) -> float:
        return mean(r.source_tokens for r in self.results) if self.results else 0.0

    @property
    def gate_accuracy(self) -> float | None:
        decisions = [r.correct_gate_decision for r in self.results if r.gate_accepted is not None]
        return sum(decisions) / len(decisions) if decisions else None

    @property
    def false_abstentions(self) -> int:
        return sum(r.gate_accepted is False and r.is_answerable and not r.failed for r in self.results)

    @property
    def false_acceptances(self) -> int:
        return sum(r.gate_accepted is True and not r.is_answerable for r in self.results)

    @property
    def failed_queries(self) -> int:
        return sum(r.failed for r in self.results)


class AdvancedRetrievalEvaluator:
    """Score ranked evidence units, not raw chunk IDs; abstained answers have no accepted hits."""
    def __init__(self, name: str, retrieve: Callable[[str, int], Awaitable[RetrievalOutcome]],
                 *, document_id: str):
        if not name.strip() or not document_id.strip():
            raise ValueError('Retriever name and corpus identity required')
        self.name = name
        self.retrieve = retrieve
        self.document_id = document_id

    async def evaluate(self, benchmark: DocumentBenchmark, k: int = 5) -> AdvancedRetrievalReport:
        if type(k) is not int or k < 1:
            raise ValueError('k must be a positive integer')
        results = []
        for case in benchmark.cases:
            start = perf_counter()
            outcome = await self.retrieve(case.query, k)
            elapsed = (perf_counter() - start) * 1000
            hits = outcome.results[:k]
            if any(r.chunk.document_id != self.document_id for r in hits):
                raise ValueError('Unexpected document in scoped benchmark results')
            ids = tuple(case.evidence_id(r.chunk, self.document_id) for r in hits)
            sample = case.sample
            metrics = calculate_metrics(list(ids), sample.relevance, k) if sample.is_answerable else None
            results.append(AdvancedQueryResult(
                query=case.query, category=case.category, is_answerable=sample.is_answerable,
                retrieved_ids=ids, metrics=metrics, latency_ms=elapsed,
                source_tokens=sum(r.chunk.token_count for r in hits),
                gate_accepted=outcome.gate_accepted, stop_reason=outcome.stop_reason,
                rounds=outcome.rounds, searches=outcome.searches, failed=outcome.failed,
            ))
        return AdvancedRetrievalReport(self.name, benchmark.name, k, tuple(results))
