
import json
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import ValidationError

from personal_ai_assistant.evaluation.generation_models import (
    GenerationSample,
    MetricScore,
    JudgeResult,
)
from personal_ai_assistant.evaluation.generation_judge import (
    LLMGenerationJudge,
)
from personal_ai_assistant.evaluation.generation_evaluator import (
    GenerationEvaluator,
)


def make_sample(**overrides) -> GenerationSample:

    values = {
        "query": "What are Swift actors?",
        "context": "[Source 1]\nActors protect mutable state.",
        "answer": "Actors protect mutable state [Source 1].",
        "expected_answer": "Actors protect mutable state.",
        "available_source_ids": (1, 2),
        "input_tokens": 100,
        "output_tokens": 50,
        "latency_ms": 25.0,
    }

    values.update(overrides)

    return GenerationSample(**values)


def make_judge_result(
    abstained: bool = False
) -> JudgeResult:

    metric = MetricScore(
        score=1.0,
        explanation="Supported by the evidence."
    )

    return JudgeResult(
        faithfulness=metric,
        correctness=metric,
        relevance=metric,
        completeness=metric,
        citation_support=metric,
        abstained=abstained
    )


def make_client(text: str, stop_reason="end_turn"):

    block = Mock()
    block.type = "text"
    block.text = text

    response = Mock()
    response.content = [block]
    response.stop_reason = stop_reason

    client = Mock()
    client.messages.create = AsyncMock(
        return_value=response
    )

    return client


class TestGenerationSample:

    @pytest.mark.parametrize("query", ["", " ", "\n"])
    def test_empty_query(self, query):

        with pytest.raises(ValueError):
            make_sample(query=query)

    @pytest.mark.parametrize("answer", ["", " ", "\n"])
    def test_empty_answer(self, answer):

        with pytest.raises(ValueError):
            make_sample(answer=answer)


class TestMetricScore:

    @pytest.mark.parametrize("score", [0.0, 0.5, 1.0])
    def test_valid_score(self, score):

        metric = MetricScore(
            score=score,
            explanation="Valid score"
        )

        assert metric.score == score

    @pytest.mark.parametrize("score", [-0.1, 1.1])
    def test_invalid_score(self, score):

        with pytest.raises(ValidationError):
            MetricScore(
                score=score,
                explanation="Invalid score"
            )

    def test_empty_explanation(self):

        with pytest.raises(ValidationError):
            MetricScore(
                score=1.0,
                explanation=""
            )


class TestDeterministicMetrics:

    @pytest.mark.parametrize(
        "answer, expected_ids, invalid_ids, validity",
        [
            (
                "Answer [Source 1]",
                (1,),
                (),
                1.0
            ),
            (
                "Answer [Source 99]",
                (99,),
                (99,),
                0.0
            ),
            (
                "Answer [Source 1] [Source 99]",
                (1, 99),
                (99,),
                0.5
            ),
            (
                "Answer [Source 1] [Source 1]",
                (1,),
                (),
                1.0
            ),
            (
                "Answer [source 2]",
                (2,),
                (),
                1.0
            ),
            (
                "Answer without citations",
                (),
                (),
                None
            ),
            (
                "Answer [Source 0]",
                (0,),
                (0,),
                0.0
            ),
        ]
    )
    def test_citation_metrics(
        self,
        answer,
        expected_ids,
        invalid_ids,
        validity
    ):

        sample = make_sample(answer=answer)

        metrics = (
            GenerationEvaluator
            .calculate_deterministic_metrics(sample)
        )

        assert metrics.cited_source_ids == expected_ids
        assert metrics.invalid_source_ids == invalid_ids
        assert metrics.citation_validity == validity
        assert metrics.has_citations == bool(expected_ids)

    def test_token_usage(self):

        metrics = (
            GenerationEvaluator
            .calculate_deterministic_metrics(make_sample())
        )

        assert metrics.input_tokens == 100
        assert metrics.output_tokens == 50
        assert metrics.total_tokens == 150

    def test_latency(self):

        metrics = (
            GenerationEvaluator
            .calculate_deterministic_metrics(make_sample())
        )

        assert metrics.latency_ms == 25.0

    def test_citation_without_available_sources(self):

        sample = make_sample(
            available_source_ids=()
        )

        metrics = (
            GenerationEvaluator
            .calculate_deterministic_metrics(sample)
        )

        assert metrics.invalid_source_ids == (1,)
        assert metrics.citation_validity == 0.0


class TestJudgeParsing:

    @pytest.mark.parametrize(
        "prefix, suffix",
        [
            ("", ""),
            ("```json\n", "\n```"),
            ("```\n", "\n```"),
            ("```JSON\n", "\n```"),
            ("  ```json\n", "\n```  "),
        ]
    )
    def test_valid_json_formats(self, prefix, suffix):

        expected = make_judge_result()

        text = (
            prefix
            + expected.model_dump_json()
            + suffix
        )

        result = LLMGenerationJudge._parse_response(text)

        assert result == expected

    @pytest.mark.parametrize(
        "text",
        [
            "not json",
            "{invalid}",
            "{}",
            "```json\n{}\n```",
            "[]",
            "",
        ]
    )
    def test_invalid_response(self, text):

        with pytest.raises(RuntimeError):
            LLMGenerationJudge._parse_response(text)

    def test_score_outside_range(self):

        data = make_judge_result().model_dump()

        data["faithfulness"]["score"] = 1.5

        with pytest.raises(RuntimeError):
            LLMGenerationJudge._parse_response(
                json.dumps(data)
            )

    def test_unexpected_field(self):

        data = make_judge_result().model_dump()
        data["unexpected"] = True

        with pytest.raises(RuntimeError):
            LLMGenerationJudge._parse_response(
                json.dumps(data)
            )


class TestLLMGenerationJudge:

    @pytest.mark.asyncio
    async def test_evaluate(self):

        expected = make_judge_result()

        client = make_client(
            expected.model_dump_json()
        )

        judge = LLMGenerationJudge(client=client)

        result = await judge.evaluate(make_sample())

        assert result == expected

        client.messages.create.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_markdown_response(self):

        expected = make_judge_result()

        client = make_client(
            "```json\n"
            + expected.model_dump_json()
            + "\n```"
        )

        judge = LLMGenerationJudge(client=client)

        result = await judge.evaluate(make_sample())

        assert result == expected

    @pytest.mark.asyncio
    async def test_missing_expected_answer(self):

        client = make_client(
            make_judge_result().model_dump_json()
        )

        judge = LLMGenerationJudge(client=client)

        result = await judge.evaluate(
            make_sample(expected_answer=None)
        )

        assert result.correctness is None
        assert result.completeness is None

    @pytest.mark.asyncio
    async def test_unexpected_stop_reason(self):

        client = make_client(
            "",
            stop_reason="max_tokens"
        )

        judge = LLMGenerationJudge(client=client)

        with pytest.raises(RuntimeError):
            await judge.evaluate(make_sample())

    @pytest.mark.asyncio
    async def test_empty_response(self):

        client = make_client("")

        judge = LLMGenerationJudge(client=client)

        with pytest.raises(RuntimeError):
            await judge.evaluate(make_sample())

    @pytest.mark.parametrize("max_tokens", [0, -1])
    def test_invalid_max_tokens(self, max_tokens):

        with pytest.raises(ValueError):
            LLMGenerationJudge(
                client=Mock(),
                max_tokens=max_tokens
            )


class TestGenerationEvaluator:

    @pytest.mark.asyncio
    async def test_evaluate(self):

        judge = Mock()
        judge.evaluate = AsyncMock(
            return_value=make_judge_result()
        )

        evaluator = GenerationEvaluator(judge=judge)

        sample = make_sample()

        result = await evaluator.evaluate(sample)

        assert result.query == sample.query
        assert result.judge.faithfulness.score == 1.0
        assert result.deterministic.citation_validity == 1.0
        assert result.correct_abstention is True

        judge.evaluate.assert_awaited_once_with(sample)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "is_answerable, abstained, expected",
        [
            (True, False, True),
            (True, True, False),
            (False, True, True),
            (False, False, False),
        ]
    )
    async def test_abstention_behavior(
        self,
        is_answerable,
        abstained,
        expected
    ):

        judge = Mock()
        judge.evaluate = AsyncMock(
            return_value=make_judge_result(
                abstained=abstained
            )
        )

        evaluator = GenerationEvaluator(judge=judge)

        sample = make_sample(
            is_answerable=is_answerable
        )

        result = await evaluator.evaluate(sample)

        assert result.correct_abstention is expected

    @pytest.mark.asyncio
    async def test_no_citations(self):

        judge = Mock()
        judge.evaluate = AsyncMock(
            return_value=make_judge_result()
        )

        evaluator = GenerationEvaluator(judge=judge)

        result = await evaluator.evaluate(
            make_sample(answer="Actors protect mutable state.")
        )

        assert result.judge.citation_support is None
        assert result.deterministic.citation_validity is None
        assert result.deterministic.has_citations is False

    @pytest.mark.asyncio
    async def test_invalid_citation_does_not_change_faithfulness(
        self
    ):

        judge = Mock()
        judge.evaluate = AsyncMock(
            return_value=make_judge_result()
        )

        evaluator = GenerationEvaluator(judge=judge)

        result = await evaluator.evaluate(
            make_sample(
                answer="Actors protect mutable state [Source 99]."
            )
        )

        assert result.deterministic.citation_validity == 0.0
        assert result.judge.faithfulness.score == 1.0
