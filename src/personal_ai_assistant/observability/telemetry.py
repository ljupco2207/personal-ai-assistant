"""Scoped OpenTelemetry instrumentation, independent of global AI SDK providers."""
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter

from opentelemetry.context import Context
from opentelemetry.trace import set_span_in_context, Status, StatusCode
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, ConsoleSpanExporter
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import ConsoleMetricExporter, PeriodicExportingMetricReader

from .status import resolve_status
from .isolation import report_failure
from opentelemetry.sdk.metrics.view import View, ExplicitBucketHistogramAggregation

AI_DURATION_BUCKETS_MS = (1, 5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000, 15000, 20000, 30000, 45000, 60000, 90000, 120000, 180000, 300000)

_runtime = ContextVar('assistant_telemetry', default=None)
_parent = ContextVar('assistant_telemetry_parent', default=None)


class Telemetry:
    def __init__(self, span_exporter, metric_reader):
        resource = Resource.create({'service.name': 'personal-ai-assistant'})
        self.traces = TracerProvider(resource=resource)
        if span_exporter is not None:
            self.traces.add_span_processor(SimpleSpanProcessor(span_exporter))
        self.metrics = MeterProvider(resource=resource, metric_readers=[metric_reader], views=[View(instrument_name="assistant.operation.duration", aggregation=ExplicitBucketHistogramAggregation(boundaries=AI_DURATION_BUCKETS_MS))])
        self.tracer = self.traces.get_tracer('personal-ai-assistant')
        meter = self.metrics.get_meter('personal-ai-assistant')
        self.executions = meter.create_counter('assistant.operation.executions')
        self.duration = meter.create_histogram('assistant.operation.duration', unit='ms')
        self.active = meter.create_up_down_counter('assistant.operation.active')

    @contextmanager
    def activate(self):
        token = _runtime.set(self)
        parent = _parent.set(None)
        try:
            yield self
        finally:
            _parent.reset(parent)
            _runtime.reset(token)

    def shutdown(self):
        try:
            _safe(self.traces.shutdown)
        finally:
            _safe(self.metrics.shutdown)


@contextmanager
def console_telemetry():
    runtime = Telemetry(ConsoleSpanExporter(), PeriodicExportingMetricReader(
        ConsoleMetricExporter(), export_interval_millis=60000))
    try:
        with runtime.activate():
            yield runtime
    finally:
        runtime.shutdown()


def _safe(call, *args, **kwargs):
    try:
        return call(*args, **kwargs)
    except Exception:
        report_failure()
        return None


async def observe(name, operation, status_resolver):
    runtime = _runtime.get()
    if runtime is None:
        return await operation()
    # Explicit parent context avoids attaching our spans to Langfuse's global context.
    parent = _parent.get()
    context = set_span_in_context(parent, Context()) if parent is not None else Context()
    span = _safe(runtime.tracer.start_span, name, context=context)
    token = _parent.set(span if span is not None else parent)
    attributes = {'operation.name': name}
    _safe(runtime.active.add, 1, attributes)
    started = perf_counter()
    status = 'raised'
    try:
        result = await operation()
        status = resolve_status(result, status_resolver)
        return result
    finally:
        _parent.reset(token)
        elapsed = (perf_counter() - started) * 1000
        _safe(runtime.active.add, -1, attributes)
        _safe(runtime.executions.add, 1, {**attributes, 'operation.status': status})
        _safe(runtime.duration.record, elapsed, attributes)
        if span is not None:
            _safe(span.set_attribute, 'operation.status', status)
            if status in {'raised', 'failed', 'timeout'}:
                _safe(span.set_status, Status(StatusCode.ERROR))
            _safe(span.end)
