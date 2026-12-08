import asyncio
import pytest
from personal_ai_assistant.evaluation.rag_quality import RAGQualityEvaluator, RAGOutput, FailureType, retrieval_scores
from personal_ai_assistant.evaluation.response_quality import ResponseAssessment
from personal_ai_assistant.evaluation.evaluation_case import EvaluationCase
from personal_ai_assistant.evaluation.evaluation_core import EvaluationRunner, EvaluationDataset


class Judge:
    def __init__(self, score):
        self.score = score

    async def assess(self, case, output):
        return ResponseAssessment({'correctness': self.score})


CASE = EvaluationCase('q', 'question')


def evaluator(score=1.0):
    return RAGQualityEvaluator(Judge(score), {'q': {'a': 3}}, {'recall': 1.0}, {'correctness': 0.9}, k=2)


@pytest.mark.parametrize('ids,score,expected', [(('a',),1,FailureType.SUCCESS),(('b',),1,FailureType.RETRIEVAL),(('a',),0,FailureType.GENERATION),(('b',),0,FailureType.COMBINED),(('a',),None,FailureType.GENERATION)])
def test_classification(ids, score, expected):
    report = asyncio.run(evaluator(score).assess(CASE, RAGOutput(ids, '', 'answer')))
    assert report.failure_type == expected
    assert report.passed == (expected == FailureType.SUCCESS)


def test_metrics():
    m = retrieval_scores(('a','x','b'), {'a':3,'b':2,'c':1}, 3)
    assert m['precision'] == pytest.approx(2/3)
    assert m['recall'] == pytest.approx(2/3)
    assert m['f1'] == pytest.approx(2/3)
    assert m['reciprocal_rank'] == 1
    assert 0 < m['ndcg'] < 1


def test_duplicate_ids():
    m = retrieval_scores(('a','a'), {'a':3}, 2)
    assert m['precision'] == .5 and m['recall'] == 1


def test_empty():
    m = retrieval_scores((), {'a':3}, 2)
    assert m['f1'] == 0 and m['ndcg'] == 0


def test_unanswerable():
    m = retrieval_scores((), {}, 2)
    assert m['recall'] is None and m['empty_retrieval'] == 1


@pytest.mark.parametrize('k', [0,-1,True])
def test_invalid_k(k):
    with pytest.raises(ValueError):
        retrieval_scores((), {}, k)


def test_invalid_grade():
    with pytest.raises(ValueError):
        retrieval_scores(('a',), {'a':-1}, 2)


def test_core_integration():
    async def execute(case):
        return RAGOutput(('a',), '', 'answer')
    report = asyncio.run(EvaluationRunner((evaluator(),)).run(EvaluationDataset((CASE,)), execute))
    assert report.cases[0].results[0].passed


def test_unknown_case():
    with pytest.raises(KeyError):
        asyncio.run(evaluator().assess(EvaluationCase('unknown','q'), RAGOutput((), '', 'answer')))
