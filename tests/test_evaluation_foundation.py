import asyncio
import pytest
from personal_ai_assistant.evaluation.evaluation_case import EvaluationCase
from personal_ai_assistant.evaluation.evaluation_suite import EvaluationSuite
from personal_ai_assistant.evaluation.dataset_store import DatasetStore
from personal_ai_assistant.evaluation.execution_protocol import ExecutionOutput
from personal_ai_assistant.evaluation.rule_based_evaluator import ExpectedBehaviorEvaluator
from personal_ai_assistant.evaluation.evaluation_runner import EvaluationRunner
from personal_ai_assistant.evaluation.evaluation_report import ReportSummary
from personal_ai_assistant.evaluation.evaluation_core import EvaluationResult

@pytest.fixture
def case():
    return EvaluationCase('a', 'question', 'answer', 'search', 'rag', ('golden',))

@pytest.mark.parametrize('suffix', ['.json', '.jsonl'])
def test_roundtrip(tmp_path, case, suffix):
    suite = EvaluationSuite((case,), 'v2')
    path = tmp_path / ('data' + suffix)
    DatasetStore.save(suite, path)
    assert DatasetStore.load(path) == suite

@pytest.mark.parametrize('kwargs', [{'id':''}, {'input':' '}, {'tags':'bad'}, {'expected_output':3}, {'expected_tool':' '}])
def test_invalid_case(kwargs):
    values = {'id':'a', 'input':'q'} | kwargs
    with pytest.raises(ValueError): EvaluationCase(**values)

def test_duplicate(case):
    with pytest.raises(ValueError): EvaluationSuite((case, case))

def test_filter(case):
    suite = EvaluationSuite((case,))
    assert suite.filter(category='rag', tag='golden') == (case,)
    assert suite.filter(tag='missing') == ()

@pytest.mark.parametrize('data', ['{}', '{bad', '{"version":"1","cases":[{"id":"a","input":"q","tags":"x"}]}'])
def test_invalid_dataset(tmp_path, data):
    path = tmp_path / 'bad.json'; path.write_text(data)
    with pytest.raises(ValueError): DatasetStore.load(path)

@pytest.mark.parametrize('output,score,passed', [(ExecutionOutput('answer',('search',)),1,True),(ExecutionOutput('answer'),.5,False),(ExecutionOutput('wrong'),0,False)])
def test_behavior(case, output, score, passed):
    result = asyncio.run(ExpectedBehaviorEvaluator().evaluate(case, output))
    assert (result.score,result.passed) == (score,passed)

def test_missing_expectations():
    with pytest.raises(ValueError): asyncio.run(ExpectedBehaviorEvaluator().evaluate(EvaluationCase('a','q'), ExecutionOutput('x')))

def test_runner_isolation(case):
    async def target(c):
        if c.id == 'error': raise RuntimeError('secret')
        if c.id == 'bad': return 'invalid'
        return ExecutionOutput('answer', ('search',))
    suite = EvaluationSuite((EvaluationCase('error','q'), EvaluationCase('bad','q'), case, EvaluationCase('fail','q','wrong')))
    report = asyncio.run(EvaluationRunner((ExpectedBehaviorEvaluator(),)).run(suite,target))
    assert ReportSummary.from_report(report) == ReportSummary(4,1,1,2,.5)
    assert report.cases[0].errors == ('execution_failed',)
    assert ReportSummary.from_report(report).pass_rate == .25

def test_evaluator_failure_isolation(case):
    class Broken:
        name = 'broken'
        async def evaluate(self, case, output): raise RuntimeError('secret')
    async def target(c): return ExecutionOutput('answer', ('search',))
    report = asyncio.run(EvaluationRunner((Broken(), ExpectedBehaviorEvaluator())).run(EvaluationSuite((case,)),target))
    assert report.cases[0].results == (EvaluationResult('expected_behavior',1,'All expectations matched',True),)
    assert ReportSummary.from_report(report).errored == 1
