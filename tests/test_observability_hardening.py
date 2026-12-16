import asyncio
import sys
from types import SimpleNamespace
import pytest
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from personal_ai_assistant.observability.telemetry import Telemetry, AI_DURATION_BUCKETS_MS
from personal_ai_assistant.observability.tracing import trace_operation


@pytest.mark.parametrize('provider', ['langsmith', 'langfuse'])
@pytest.mark.parametrize('phase', ['before', 'after'])
@pytest.mark.parametrize('error', [None, ValueError('private-business'), asyncio.CancelledError()])
def test_sdk_failure_preserves_execution(monkeypatch, caplog, provider, phase, error):
    monkeypatch.setenv('OBSERVABILITY_PROVIDER', provider)
    for key in ('LANGFUSE_PUBLIC_KEY', 'LANGFUSE_SECRET_KEY', 'LANGSMITH_API_KEY'):
        monkeypatch.setenv(key, 'fake')
    monkeypatch.setenv('ASSISTANT_LANGSMITH_TRACING', 'true')
    monkeypatch.setenv('LANGSMITH_TRACING', 'true')
    def broken():
        raise RuntimeError('private-sdk')
    def traceable(**kwargs):
        def decorate(fn):
            async def wrapped():
                if phase == 'before': broken()
                await fn()
                broken()
            return wrapped
        return decorate
    class Observation:
        def __enter__(self):
            if phase == 'before': broken()
            return self
        def update(self, **kwargs): broken()
        def __exit__(self, *args): return False
    monkeypatch.setitem(sys.modules, 'langsmith', SimpleNamespace(traceable=traceable))
    monkeypatch.setitem(sys.modules, 'langfuse', SimpleNamespace(get_client=lambda: SimpleNamespace(start_as_current_observation=lambda **kw: Observation())))
    calls = []
    @trace_operation('test')
    async def run():
        calls.append(1)
        if error is not None: raise error
        return 'private-result'
    if error is None:
        assert asyncio.run(run()) == 'private-result'
    else:
        with pytest.raises(type(error)) as caught: asyncio.run(run())
        assert caught.value is error
    assert calls == [1]
    assert 'private-' not in caplog.text


def test_ai_histogram_boundaries():
    reader = InMemoryMetricReader()
    runtime = Telemetry(None, reader)
    try:
        runtime.duration.record(19483, {'operation.name': 'test'})
        metrics = [m for r in reader.get_metrics_data().resource_metrics for s in r.scope_metrics for m in s.metrics]
        point, = next(m for m in metrics if m.name == 'assistant.operation.duration').data.data_points
        assert tuple(point.explicit_bounds) == AI_DURATION_BUCKETS_MS
        assert point.bucket_counts[AI_DURATION_BUCKETS_MS.index(20000)] == 1
        assert point.count == 1
    finally:
        runtime.shutdown()
