
import pytest

from personal_ai_assistant.evaluation.generation_models import (
    DeterministicMetrics,
    GenerationEvaluationResult,
    JudgeResult,
    MetricScore,
)
from personal_ai_assistant.evaluation.generation_report import (
    GenerationEvaluationReport,
)


def make_score(
    score: float | None,
) -> MetricScore | None:

    if score is None:
        return None

    return MetricScore(
        score=score,
        explanation="Test evaluation",
    )


def make_result(
    query: str = "Test question",
    faithfulness: float | None = 1.0,
    correctness: float | None = 1.0,
    relevance: float = 1.0,
    completeness: float | None = 1.0,
    citation_support: float | None = 1.0,
    citation_validity: float | None = 1.0,
    has_citations: bool = True,
    correct_abstention: bool = True,
    abstained: bool = False,
    input_tokens: int = 100,
    output_tokens: int = 50,
    latency_ms: float = 200.0,
) -> GenerationEvaluationResult:

    return GenerationEvaluationResult(
        query=query,
        deterministic=DeterministicMetrics(
            cited_source_ids=(1,) if has_citations else (),
            invalid_source_ids=(),
            citation_validity=citation_validity,
            has_citations=has_citations,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
        ),
        judge=JudgeResult(
            faithfulness=make_score(faithfulness),
            correctness=make_score(correctness),
            relevance=MetricScore(
                score=relevance,
                explanation="Test relevance",
            ),
            completeness=make_score(completeness),
            citation_support=make_score(citation_support),
            abstained=abstained,
        ),
        correct_abstention=correct_abstention,
    )


class TestGenerationEvaluationReport:

    def test_total_queries(self):

        report = GenerationEvaluationReport(
            dataset_name="Test Dataset",
            results=(
                make_result(),
                make_result(),
                make_result(),
            ),
        )

        assert report.total_queries == 3

    @pytest.mark.parametrize(
        "metric_name",
        [
            "faithfulness",
            "correctness",
            "relevance",
            "completeness",
            "citation_support",
        ],
    )
    def test_average_quality_metrics(self, metric_name):

        report = GenerationEvaluationReport(
            dataset_name="Test Dataset",
            results=(
                make_result(**{metric_name: 1.0}),
                make_result(**{metric_name: 0.6}),
            ),
        )

        assert report.average_score(
            metric_name
        ) == pytest.approx(0.8)

        assert getattr(
            report,
            f"average_{metric_name}",
        ) == pytest.approx(0.8)

    def test_missing_metrics_are_excluded(self):

        report = GenerationEvaluationReport(
            dataset_name="Test Dataset",
            results=(
                make_result(faithfulness=1.0),
                make_result(faithfulness=None),
                make_result(faithfulness=0.8),
            ),
        )

        assert report.average_faithfulness == pytest.approx(
            0.9
        )

    def test_all_metrics_missing(self):

        report = GenerationEvaluationReport(
            dataset_name="Test Dataset",
            results=(
                make_result(correctness=None),
                make_result(correctness=None),
            ),
        )

        assert report.average_correctness is None

    def test_average_citation_validity(self):

        report = GenerationEvaluationReport(
            dataset_name="Test Dataset",
            results=(
                make_result(citation_validity=1.0),
                make_result(citation_validity=0.5),
                make_result(
                    citation_validity=None,
                    has_citations=False,
                    citation_support=None,
                ),
            ),
        )

        assert report.average_citation_validity == (
            pytest.approx(0.75)
        )

    def test_citation_rate(self):

        report = GenerationEvaluationReport(
            dataset_name="Test Dataset",
            results=(
                make_result(has_citations=True),
                make_result(has_citations=True),
                make_result(
                    has_citations=False,
                    citation_validity=None,
                    citation_support=None,
                ),
            ),
        )

        assert report.citation_rate == pytest.approx(
            2 / 3
        )

    def test_abstention_accuracy(self):

        report = GenerationEvaluationReport(
            dataset_name="Test Dataset",
            results=(
                make_result(correct_abstention=True),
                make_result(correct_abstention=True),
                make_result(correct_abstention=False),
            ),
        )

        assert report.abstention_accuracy == (
            pytest.approx(2 / 3)
        )

    def test_token_aggregation(self):

        report = GenerationEvaluationReport(
            dataset_name="Test Dataset",
            results=(
                make_result(
                    input_tokens=100,
                    output_tokens=50,
                ),
                make_result(
                    input_tokens=200,
                    output_tokens=100,
                ),
            ),
        )

        assert report.total_input_tokens == 300
        assert report.total_output_tokens == 150
        assert report.total_tokens == 450
        assert report.average_tokens == 225.0

    def test_latency_aggregation(self):

        report = GenerationEvaluationReport(
            dataset_name="Test Dataset",
            results=(
                make_result(latency_ms=100.0),
                make_result(latency_ms=200.0),
                make_result(latency_ms=300.0),
            ),
        )

        assert report.average_latency_ms == 200.0
        assert report.max_latency_ms == 300.0

    def test_empty_report(self):

        report = GenerationEvaluationReport(
            dataset_name="Empty Dataset",
            results=(),
        )

        assert report.total_queries == 0

        assert report.average_faithfulness is None
        assert report.average_correctness is None
        assert report.average_relevance is None
        assert report.average_completeness is None
        assert report.average_citation_support is None

        assert report.average_citation_validity is None
        assert report.citation_rate is None
        assert report.abstention_accuracy is None

        assert report.total_input_tokens == 0
        assert report.total_output_tokens == 0
        assert report.total_tokens == 0
        assert report.average_tokens == 0.0

        assert report.average_latency_ms == 0.0
        assert report.max_latency_ms == 0.0
