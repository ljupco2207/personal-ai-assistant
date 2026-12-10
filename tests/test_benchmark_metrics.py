import pytest
from personal_ai_assistant.benchmarking.benchmark_metrics import percentile, rate, RequestMetrics
from personal_ai_assistant.benchmarking.benchmark_config import BenchmarkConfig


def test_percentile():
    assert percentile([2,3,18],95)==18
    assert percentile([],95) is None


def test_rate():
    assert rate(100,5)==20
    assert rate(100,0) is None


def test_metrics():
    m=RequestMetrics(5,1,4,20,4,0,1,2)
    assert m.generation_rate==2
    assert m.prefill_rate==20
    assert m.approximate_tpot==1


def test_config():
    with pytest.raises(ValueError):
        BenchmarkConfig(context=1)
    assert BenchmarkConfig().payload('x')['options']['seed']==42
