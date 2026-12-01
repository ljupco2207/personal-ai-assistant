
from unittest.mock import Mock

import pytest

from personal_ai_assistant.evaluation.evaluation_dataset import (
    EvaluationSample,
    EvaluationDataset,
)
from personal_ai_assistant.evaluation.retrieval_metrics import (
    calculate_metrics,
)
from personal_ai_assistant.evaluation.retrieval_evaluator import (
    RetrievalEvaluator,
    EvaluationReport,
    QueryEvaluationResult,
)


class TestEvaluationSample:

    def test_relevant_documents(self):

        sample = EvaluationSample(
            query="What are embeddings?",
            relevance={
                "ai.md": 3,
                "python.md": 1,
                "swift.md": 0,
            },
        )

        assert sample.relevant_documents == {
            "ai.md",
            "python.md",
        }

        assert sample.is_answerable is True

    def test_unanswerable_sample(self):

        sample = EvaluationSample(
            query="What is Kubernetes?",
            relevance={},
        )

        assert sample.is_answerable is False
        assert sample.relevant_documents == set()

    @pytest.mark.parametrize("query", ["", " ", "\n"])
    def test_invalid_query(self, query):

        with pytest.raises(ValueError):
            EvaluationSample(
                query=query,
                relevance={},
            )

    @pytest.mark.parametrize("grade", [-1, 4, 1.5, True])
    def test_invalid_relevance_grade(self, grade):

        with pytest.raises(ValueError):
            EvaluationSample(
                query="Question",
                relevance={"document.md": grade},
            )

    def test_invalid_document_id(self):

        with pytest.raises(ValueError):
            EvaluationSample(
                query="Question",
                relevance={"": 3},
            )


class TestEvaluationDataset:

    def test_sample_categories(self):

        answerable = EvaluationSample(
            query="What is RAG?",
            relevance={"ai.md": 3},
        )

        unanswerable = EvaluationSample(
            query="What is Kubernetes?",
            relevance={},
        )

        dataset = EvaluationDataset(
            name="Benchmark",
            samples=(answerable, unanswerable),
        )

        assert dataset.answerable_samples == (answerable,)
        assert dataset.unanswerable_samples == (unanswerable,)

    def test_empty_dataset(self):

        with pytest.raises(ValueError):
            EvaluationDataset(
                name="Benchmark",
                samples=(),
            )

    def test_empty_name(self):

        with pytest.raises(ValueError):
            EvaluationDataset(
                name="",
                samples=(
                    EvaluationSample(
                        query="Question",
                        relevance={},
                    ),
                ),
            )


class TestRetrievalMetrics:

    def test_perfect_retrieval(self):

        metrics = calculate_metrics(
            retrieved_ids=["a", "b", "c"],
            relevance={"a": 3, "b": 2, "c": 1},
            k=3,
        )

        assert metrics.precision == 1.0
        assert metrics.recall == 1.0
        assert metrics.hit == 1.0
        assert metrics.reciprocal_rank == 1.0
        assert metrics.average_precision == 1.0
        assert metrics.ndcg == pytest.approx(1.0)

    def test_no_relevant_results(self):

        metrics = calculate_metrics(
            retrieved_ids=["x", "y", "z"],
            relevance={"a": 3},
            k=3,
        )

        assert metrics.precision == 0.0
        assert metrics.recall == 0.0
        assert metrics.hit == 0.0
        assert metrics.reciprocal_rank == 0.0
        assert metrics.average_precision == 0.0
        assert metrics.ndcg == 0.0

    def test_empty_results(self):

        metrics = calculate_metrics(
            retrieved_ids=[],
            relevance={"a": 3},
            k=3,
        )

        assert metrics.precision == 0.0
        assert metrics.recall == 0.0
        assert metrics.ndcg == 0.0

    def test_partial_retrieval(self):

        metrics = calculate_metrics(
            retrieved_ids=["a", "x", "b"],
            relevance={"a": 3, "b": 2, "c": 1},
            k=3,
        )

        assert metrics.precision == pytest.approx(2 / 3)
        assert metrics.recall == pytest.approx(2 / 3)
        assert metrics.hit == 1.0
        assert metrics.reciprocal_rank == 1.0

        assert metrics.average_precision == pytest.approx(
            (1 + 2 / 3) / 3
        )

    def test_reciprocal_rank(self):

        metrics = calculate_metrics(
            retrieved_ids=["x", "y", "a"],
            relevance={"a": 3},
            k=3,
        )

        assert metrics.reciprocal_rank == pytest.approx(
            1 / 3
        )

    def test_duplicate_documents(self):

        metrics = calculate_metrics(
            retrieved_ids=["a", "a", "b"],
            relevance={"a": 3, "b": 2},
            k=3,
        )

        assert metrics.precision == pytest.approx(2 / 3)
        assert metrics.recall == 1.0

    def test_fixed_k_denominator(self):

        metrics = calculate_metrics(
            retrieved_ids=["a"],
            relevance={"a": 3},
            k=5,
        )

        assert metrics.precision == 0.2
        assert metrics.recall == 1.0

    def test_results_beyond_k_are_ignored(self):

        metrics = calculate_metrics(
            retrieved_ids=["x", "y", "a"],
            relevance={"a": 3},
            k=2,
        )

        assert metrics.hit == 0.0
        assert metrics.recall == 0.0

    def test_ranking_quality(self):

        relevance = {"a": 3, "b": 2, "c": 1}

        good = calculate_metrics(
            retrieved_ids=["a", "b", "c"],
            relevance=relevance,
            k=3,
        )

        bad = calculate_metrics(
            retrieved_ids=["c", "b", "a"],
            relevance=relevance,
            k=3,
        )

        assert good.precision == bad.precision
        assert good.recall == bad.recall
        assert good.ndcg > bad.ndcg

    @pytest.mark.parametrize("k", [0, -1])
    def test_invalid_k(self, k):

        with pytest.raises(ValueError):
            calculate_metrics(
                retrieved_ids=["a"],
                relevance={"a": 3},
                k=k,
            )

    def test_unanswerable_query(self):

        with pytest.raises(ValueError):
            calculate_metrics(
                retrieved_ids=["a"],
                relevance={},
                k=3,
            )


class TestRetrievalEvaluator:

    def test_evaluate_dataset(self):

        result = Mock()
        result.chunk.source = "/workspace/ai.md"

        retriever = Mock()

        retriever.retrieve.side_effect = [
            [result],
            [],
        ]

        dataset = EvaluationDataset(
            name="Test benchmark",
            samples=(
                EvaluationSample(
                    query="What is RAG?",
                    relevance={"ai.md": 3},
                ),
                EvaluationSample(
                    query="What is Kubernetes?",
                    relevance={},
                ),
            ),
        )

        evaluator = RetrievalEvaluator(
            retriever=retriever,
            retriever_name="Mock retriever",
        )

        report = evaluator.evaluate(dataset, k=3)

        assert report.total_queries == 2
        assert len(report.answerable_results) == 1
        assert len(report.unanswerable_results) == 1

        assert report.average_metrics is not None

        assert report.average_metrics.precision == (
            pytest.approx(1 / 3)
        )

        assert report.average_metrics.recall == 1.0
        assert report.empty_retrieval_rate == 1.0

        assert report.results[0].retrieved_ids == (
            "ai.md",
        )

        assert report.results[1].metrics is None
        assert report.average_latency_ms >= 0

        assert retriever.retrieve.call_count == 2

    def test_only_unanswerable_queries(self):

        retriever = Mock()
        retriever.retrieve.return_value = []

        dataset = EvaluationDataset(
            name="Unanswerable benchmark",
            samples=(
                EvaluationSample(
                    query="Unknown question",
                    relevance={},
                ),
            ),
        )

        evaluator = RetrievalEvaluator(
            retriever=retriever,
            retriever_name="Mock retriever",
        )

        report = evaluator.evaluate(dataset)

        assert report.average_metrics is None
        assert report.empty_retrieval_rate == 1.0

    def test_invalid_k(self):

        evaluator = RetrievalEvaluator(
            retriever=Mock(),
            retriever_name="Mock retriever",
        )

        dataset = EvaluationDataset(
            name="Benchmark",
            samples=(
                EvaluationSample(
                    query="Question",
                    relevance={"a": 3},
                ),
            ),
        )

        with pytest.raises(ValueError):
            evaluator.evaluate(dataset, k=0)


class TestEvaluationReport:

    @staticmethod
    def make_report(latencies):

        return EvaluationReport(
            retriever_name="Test",
            dataset_name="Benchmark",
            k=3,
            results=tuple(
                QueryEvaluationResult(
                    query=f"Question {index}",
                    category="general",
                    is_answerable=False,
                    retrieved_ids=(),
                    metrics=None,
                    latency_ms=latency,
                )
                for index, latency in enumerate(latencies)
            ),
        )

    def test_latency_statistics(self):

        report = self.make_report(
            [10.0, 20.0, 30.0, 40.0, 50.0]
        )

        assert report.average_latency_ms == 30.0
        assert report.p50_latency_ms == 30.0
        assert report.p95_latency_ms == pytest.approx(48.0)
        assert report.p99_latency_ms == pytest.approx(49.6)
        assert report.max_latency_ms == 50.0

    def test_single_latency(self):

        report = self.make_report([25.0])

        assert report.p50_latency_ms == 25.0
        assert report.p95_latency_ms == 25.0
        assert report.p99_latency_ms == 25.0

    def test_empty_report(self):

        report = self.make_report([])

        assert report.average_latency_ms == 0.0
        assert report.p95_latency_ms == 0.0
        assert report.max_latency_ms == 0.0
        assert report.average_metrics is None
        assert report.empty_retrieval_rate is None

    @pytest.mark.parametrize("percentile", [-1, 101])
    def test_invalid_percentile(self, percentile):

        report = self.make_report([10.0])

        with pytest.raises(ValueError):
            report.latency_percentile(percentile)
