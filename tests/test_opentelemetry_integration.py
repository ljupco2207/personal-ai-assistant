import asyncio
import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from personal_ai_assistant.observability.telemetry import Telemetry
from personal_ai_assistant.observability.tracing import trace_operation


@pytest.fixture
def telemetry(monkeypatch):
    monkeypatch.setenv('OBSERVABILITY_PROVIDER', 'none')
    exporter = InMemorySpanExporter()
    reader = InMemoryMetricReader()
    runtime = Telemetry(exporter, reader)
    yield runtime, exporter, reader
    runtime.shutdown()


def test_nested_parallel_and_metrics(telemetry):
    runtime, exporter, reader = telemetry
    @trace_operation('child')
    async def child(value):
        await asyncio.sleep(0)
        return value
    @trace_operation('parent')
    async def parent():
        return await asyncio.gather(child('private'), child('secret'))
    with runtime.activate():
        assert asyncio.run(parent()) == ['private', 'secret']
    spans = exporter.get_finished_spans()
    root = next(s for s in spans if s.name == 'parent')
    assert len(spans) == 3 and root.parent is None
    assert all(s.parent.span_id == root.context.span_id for s in spans if s.name == 'child')
    assert all(s.context.trace_id == root.context.trace_id for s in spans)
    assert all(dict(s.attributes) == {'operation.status': 'success'} for s in spans)
    metrics = [m for r in reader.get_metrics_data().resource_metrics for scope in r.scope_metrics for m in scope.metrics]
    by_name = {m.name: m.data.data_points for m in metrics}
    assert sum(p.value for p in by_name['assistant.operation.executions']) == 3
    assert sum(p.count for p in by_name['assistant.operation.duration']) == 3
    assert all(p.value == 0 for p in by_name['assistant.operation.active'])


@pytest.mark.parametrize('error', [ValueError('private'), asyncio.CancelledError()])
def test_failure_preserved(telemetry, error):
    runtime, exporter, reader = telemetry
    @trace_operation('failure')
    async def fail():
        raise error
    with runtime.activate(), pytest.raises(type(error)) as caught:
        asyncio.run(fail())
    assert caught.value is error
    span, = exporter.get_finished_spans()
    assert not span.events
    assert dict(span.attributes) == {'operation.status': 'raised'}
    assert span.status.status_code.name == 'ERROR'


def test_inactive(telemetry):
    runtime, exporter, reader = telemetry
    @trace_operation('inactive')
    async def run():
        return 42
    assert asyncio.run(run()) == 42
    assert not exporter.get_finished_spans()


def test_metric_failure_does_not_repeat_operation(telemetry, monkeypatch):
    runtime, exporter, reader = telemetry
    calls = []
    def broken(*args, **kwargs):
        raise RuntimeError('export failure')
    monkeypatch.setattr(runtime.executions, 'add', broken)
    @trace_operation('operation')
    async def run():
        calls.append(1)
        return 42
    with runtime.activate():
        assert asyncio.run(run()) == 42
    assert calls == [1]
