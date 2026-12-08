import asyncio
import pytest
from personal_ai_assistant.evaluation.response_quality import (
    ClaimAssessment, ClaimStatus, ResponseAssessment, ResponseQualityEvaluator)
from personal_ai_assistant.evaluation.evaluation_case import EvaluationCase
from personal_ai_assistant.evaluation.execution_protocol import ExecutionOutput
from personal_ai_assistant.evaluation.evaluation_runner import EvaluationRunner
from personal_ai_assistant.evaluation.evaluation_suite import EvaluationSuite

class Judge:
    def __init__(self, result): self.result = result
    async def assess(self, case, output): return self.result

@pytest.mark.parametrize('score', [-1, 2, float('nan'), float('inf'), True])
def test_invalid_score(score):
    with pytest.raises(ValueError): ResponseAssessment({'correctness': score})

@pytest.mark.parametrize('score,passed', [(0.9, True), (0.75, False), (None, False)])
def test_threshold(score, passed):
    evaluator = ResponseQualityEvaluator(Judge(ResponseAssessment({'correctness': score, 'relevance': 1})), {'correctness': .9, 'relevance': .8})
    result = asyncio.run(evaluator.evaluate(EvaluationCase('a','question'), ExecutionOutput('answer')))
    assert result.passed is passed

def test_claims():
    claims = (ClaimAssessment('a', ClaimStatus.SUPPORTED, 'source a'), ClaimAssessment('b', ClaimStatus.CONTRADICTED, 'source c'), ClaimAssessment('c', ClaimStatus.UNVERIFIABLE))
    result = ResponseAssessment({}, claims)
    assert result.claim_support == pytest.approx(1/3)
    assert result.unsupported_claims == claims[1:]

def test_no_claims():
    assert ResponseAssessment({}).claim_support is None

def test_evidence_required():
    with pytest.raises(ValueError): ClaimAssessment('a', ClaimStatus.SUPPORTED)

def test_missing_metric():
    evaluator = ResponseQualityEvaluator(Judge(ResponseAssessment({})), {'safety': 1})
    assert not asyncio.run(evaluator.evaluate(EvaluationCase('a','question'), ExecutionOutput('answer'))).passed

def test_runner():
    evaluator = ResponseQualityEvaluator(Judge(ResponseAssessment({'correctness': .75})), {'correctness': .9})
    async def target(case): return ExecutionOutput('answer')
    report = asyncio.run(EvaluationRunner((evaluator,)).run(EvaluationSuite((EvaluationCase('a','question'),)), target))
    assert not report.cases[0].results[0].passed
