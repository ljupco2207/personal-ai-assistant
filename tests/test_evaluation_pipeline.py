import asyncio
import json
import pytest
from personal_ai_assistant.evaluation.evaluation_pipeline import EvaluationPipeline, MetricThreshold, Baseline


def run(value, rule=None, baseline=None, version='v1'):
    async def suite():
        return {'score': value}
    return asyncio.run(EvaluationPipeline(version, {'test': suite}, (rule or MetricThreshold('test.score', limit=.9),)).run(baseline))


@pytest.mark.parametrize('value,passed', [(1, True), (.9, True), (.89, False), (None, False), (float('nan'), False), (True, False), (float('inf'), False)])
def test_threshold(value, passed):
    assert run(value).passed == passed


@pytest.mark.parametrize('value,passed', [(100, True), (101, False), (99, True)])
def test_lower(value, passed):
    assert run(value, MetricThreshold('test.score', 'lower', 100)).passed == passed


@pytest.mark.parametrize('value,passed', [(.98, True), (.96, True), (.95, False)])
def test_regression(value, passed):
    assert run(value, MetricThreshold('test.score', max_regression=.02), Baseline('v1', {'test.score': .98})).passed == passed


def test_missing_baseline():
    assert not run(1, MetricThreshold('test.score', max_regression=0)).passed


def test_incompatible_baseline():
    assert not run(1, baseline=Baseline('v2', {'test.score': 1})).passed


def test_failure_isolation():
    async def bad():
        raise RuntimeError('secret')
    async def good():
        return {'score': 1}
    report = asyncio.run(EvaluationPipeline('v1', {'bad': bad, 'good': good}, (MetricThreshold('good.score'),)).run())
    assert report.metrics == {'good.score': 1}
    assert report.errors == {'bad': 'suite_failed'}
    assert report.exit_code == 1


def test_promotion(tmp_path):
    path = tmp_path / 'baseline.json'
    Baseline.promote(run(1), path)
    assert Baseline.load(path).metrics == {'test.score': 1}
    with pytest.raises(ValueError):
        Baseline.promote(run(0), path)
    assert Baseline.load(path).metrics == {'test.score': 1}


def test_report(tmp_path):
    path = tmp_path / 'report.json'
    run(1).save(path)
    assert json.loads(path.read_text())['passed'] is True


def test_timeout():
    async def slow():
        await asyncio.sleep(1)
        return {'score': 1}
    report = asyncio.run(EvaluationPipeline('v1', {'test': slow}, (MetricThreshold('test.score'),), timeout=.001).run())
    assert report.errors and not report.passed


@pytest.mark.parametrize('candidate,expected', [('A', 0), ('B', 1), ('C', 1)])
def test_demo(candidate, expected, tmp_path):
    import runpy
    main = runpy.run_path('examples/evaluation/evaluation_pipeline_demo.py')['main']
    assert asyncio.run(main(candidate, tmp_path / 'report.json')) == expected
