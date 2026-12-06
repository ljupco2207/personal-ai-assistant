"""Observability and tracing: offline demonstration."""
import asyncio
from personal_ai_assistant.multi_agent import InMemoryTelemetryExporter, Tracer, MetricsCollector, ExecutionEventRecorder, ReplayEngine

async def main():
    exporter = InMemoryTelemetryExporter()
    tracer = Tracer(exporter)
    metrics = MetricsCollector(exporter)
    recorder = ExecutionEventRecorder(exporter)
    async def worker():
        with tracer.span('worker'):
            await asyncio.sleep(0)
            metrics.record('calls','counter',1)
            recorder.record('demo','finish','worker','ok')
    with tracer.span('workflow'):
        await asyncio.gather(worker(),worker())
    assert len(exporter.spans)==3
    print('Spans:', len(exporter.spans), 'Events:', len(ReplayEngine().replay(exporter.events,'demo')))

if __name__ == "__main__":
    asyncio.run(main())
