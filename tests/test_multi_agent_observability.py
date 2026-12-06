import asyncio
from decimal import Decimal as D
import pytest
from personal_ai_assistant.multi_agent.evaluation import *
from personal_ai_assistant.multi_agent.quality_gates import QualityGate
from personal_ai_assistant.multi_agent.observability import *
from personal_ai_assistant.multi_agent.diagnostics import *
from personal_ai_assistant.multi_agent.optimization import *



@pytest.mark.asyncio
async def test_trace():
    exporter = InMemoryTelemetryExporter(); tracer = Tracer(exporter)
    async def child():
        with tracer.span('child'): await asyncio.sleep(0)
    with tracer.span('root') as root: await asyncio.gather(child(),child())
    assert all(s.parent_id == root for s in list(exporter.spans)[:2])
    assert len({s.trace_id for s in exporter.spans}) == 1


def test_trace_error():
    exporter = InMemoryTelemetryExporter(); tracer = Tracer(exporter)
    with pytest.raises(ValueError):
        with tracer.span('root'): raise ValueError('secret')
    assert exporter.spans[0].status == 'error'


def test_export_failure():
    tracer = Tracer(object())
    with tracer.span('root'): pass
    assert tracer.export_failures == 1


def test_metrics():
    exporter = InMemoryTelemetryExporter(1); metrics = MetricsCollector(exporter)
    metrics.record('calls','counter',1); metrics.record('duration','histogram',2)
    assert len(exporter.metrics)==1
    with pytest.raises(ValueError): metrics.record('calls','counter',-1)

