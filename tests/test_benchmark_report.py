from personal_ai_assistant.benchmarking.benchmark_report import BenchmarkReport
from personal_ai_assistant.benchmarking.benchmark_metrics import RequestMetrics


def test_extended_summary():
    report = BenchmarkReport('demo', 1, 10, (RequestMetrics(1), RequestMetrics(3), RequestMetrics(9, error='failed')))
    s = report.summary()
    assert s['mean_seconds'] == 2
    assert s['p99_seconds'] == 3
    assert s['requests_per_second'] == .3
    assert s['successful_requests_per_second'] == .2
    assert s['success_rate'] == 2/3


def test_empty_summary():
    s = BenchmarkReport('empty', 1, 0, ()).summary()
    assert s['mean_seconds'] is None
    assert s['p99_seconds'] is None
    assert s['requests_per_second'] is None
