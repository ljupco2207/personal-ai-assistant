
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from time import perf_counter
import math

from personal_ai_assistant.rag.retriever import Retriever

from personal_ai_assistant.evaluation.evaluation_dataset import (
    EvaluationDataset,
)
from personal_ai_assistant.evaluation.retrieval_metrics import (
    RetrievalMetrics,
    calculate_metrics,
)


@dataclass(frozen=True)
class QueryEvaluationResult:
    query: str
    category: str
    is_answerable: bool
    retrieved_ids: tuple[str, ...]
    metrics: RetrievalMetrics | None
    latency_ms: float


@dataclass(frozen=True)
class EvaluationReport:
    retriever_name: str
    dataset_name: str
    k: int
    results: tuple[QueryEvaluationResult, ...]

    @property
    def total_queries(self) -> int:
        return len(self.results)

    @property
    def answerable_results(
        self
    ) -> tuple[QueryEvaluationResult, ...]:
        return tuple(
            result
            for result in self.results
            if result.is_answerable
        )

    @property
    def unanswerable_results(
        self
    ) -> tuple[QueryEvaluationResult, ...]:
        return tuple(
            result
            for result in self.results
            if not result.is_answerable
        )

    @property
    def average_metrics(self) -> RetrievalMetrics | None:
        metrics = [
            result.metrics
            for result in self.results
            if result.metrics is not None
        ]

        if not metrics:
            return None

        return RetrievalMetrics(
            precision=mean(m.precision for m in metrics),
            recall=mean(m.recall for m in metrics),
            hit=mean(m.hit for m in metrics),
            reciprocal_rank=mean(
                m.reciprocal_rank for m in metrics
            ),
            average_precision=mean(
                m.average_precision for m in metrics
            ),
            ndcg=mean(m.ndcg for m in metrics)
        )

    @property
    def average_latency_ms(self) -> float:
        return mean(
            result.latency_ms
            for result in self.results
        ) if self.results else 0.0

    @property
    def empty_retrieval_rate(self) -> float | None:
        results = self.unanswerable_results

        if not results:
            return None

        empty_count = sum(
            not result.retrieved_ids
            for result in results
        )

        return empty_count / len(results)

    
    def latency_percentile(
        self,
        percentile: float
    ) -> float:

        if not 0 <= percentile <= 100:
            raise ValueError(
                "Percentile must be between 0 and 100"
            )

        latencies = sorted(
            result.latency_ms
            for result in self.results
        )

        if not latencies:
            return 0.0

        rank = (
            len(latencies) - 1
        ) * percentile / 100

        lower = math.floor(rank)
        upper = math.ceil(rank)

        if lower == upper:
            return latencies[lower]

        fraction = rank - lower

        return (
            latencies[lower]
            + fraction * (
                latencies[upper]
                - latencies[lower]
            )
        )

    @property
    def p50_latency_ms(self) -> float:
        return self.latency_percentile(50)

    @property
    def p95_latency_ms(self) -> float:
        return self.latency_percentile(95)

    @property
    def p99_latency_ms(self) -> float:
        return self.latency_percentile(99)

    @property
    def max_latency_ms(self) -> float:
        return max(
            (
                result.latency_ms
                for result in self.results
            ),
            default=0.0
        )



class RetrievalEvaluator:

    def __init__(
        self,
        retriever: Retriever,
        retriever_name: str
    ) -> None:
        self._retriever = retriever
        self._retriever_name = retriever_name

    def evaluate(
        self,
        dataset: EvaluationDataset,
        k: int = 5
    ) -> EvaluationReport:

        if k <= 0:
            raise ValueError("k must be positive")

        evaluations: list[QueryEvaluationResult] = []

        for sample in dataset.samples:

            start = perf_counter()

            results = self._retriever.retrieve(
                sample.query,
                k=k
            )

            latency_ms = (
                perf_counter() - start
            ) * 1000

            retrieved_ids = [
                Path(result.chunk.source).name
                for result in results[:k]
            ]

            metrics = None

            if sample.is_answerable:
                metrics = calculate_metrics(
                    retrieved_ids=retrieved_ids,
                    relevance=sample.relevance,
                    k=k
                )

            evaluations.append(
                QueryEvaluationResult(
                    query=sample.query,
                    category=sample.category,
                    is_answerable=sample.is_answerable,
                    retrieved_ids=tuple(retrieved_ids),
                    metrics=metrics,
                    latency_ms=latency_ms
                )
            )

        return EvaluationReport(
            retriever_name=self._retriever_name,
            dataset_name=dataset.name,
            k=k,
            results=tuple(evaluations)
        )
