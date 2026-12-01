
from dataclasses import dataclass
from statistics import mean
from typing import Literal

from personal_ai_assistant.evaluation.generation_models import (
    GenerationEvaluationResult,
)


JudgeMetricName = Literal[
    "faithfulness",
    "correctness",
    "relevance",
    "completeness",
    "citation_support",
]


@dataclass(frozen=True)
class GenerationEvaluationReport:

    dataset_name: str

    results: tuple[GenerationEvaluationResult, ...]

    @property
    def total_queries(self) -> int:
        return len(self.results)

    def average_score(
        self,
        metric_name: JudgeMetricName,
    ) -> float | None:

        scores = []

        for result in self.results:

            metric = getattr(
                result.judge,
                metric_name,
            )

            if metric is not None:
                scores.append(metric.score)

        return mean(scores) if scores else None

    @property
    def average_faithfulness(self) -> float | None:
        return self.average_score("faithfulness")

    @property
    def average_correctness(self) -> float | None:
        return self.average_score("correctness")

    @property
    def average_relevance(self) -> float | None:
        return self.average_score("relevance")

    @property
    def average_completeness(self) -> float | None:
        return self.average_score("completeness")

    @property
    def average_citation_support(self) -> float | None:
        return self.average_score("citation_support")

    @property
    def average_citation_validity(self) -> float | None:

        scores = [
            result.deterministic.citation_validity
            for result in self.results
            if result.deterministic.citation_validity
            is not None
        ]

        return mean(scores) if scores else None

    @property
    def citation_rate(self) -> float | None:

        if not self.results:
            return None

        return sum(
            result.deterministic.has_citations
            for result in self.results
        ) / self.total_queries

    @property
    def abstention_accuracy(self) -> float | None:

        if not self.results:
            return None

        return sum(
            result.correct_abstention
            for result in self.results
        ) / self.total_queries

    @property
    def total_input_tokens(self) -> int:

        return sum(
            result.deterministic.input_tokens
            for result in self.results
        )

    @property
    def total_output_tokens(self) -> int:

        return sum(
            result.deterministic.output_tokens
            for result in self.results
        )

    @property
    def total_tokens(self) -> int:

        return (
            self.total_input_tokens
            + self.total_output_tokens
        )

    @property
    def average_tokens(self) -> float:

        if not self.results:
            return 0.0

        return self.total_tokens / self.total_queries

    @property
    def average_latency_ms(self) -> float:

        if not self.results:
            return 0.0

        return mean(
            result.deterministic.latency_ms
            for result in self.results
        )

    @property
    def max_latency_ms(self) -> float:

        return max(
            (
                result.deterministic.latency_ms
                for result in self.results
            ),
            default=0.0,
        )
