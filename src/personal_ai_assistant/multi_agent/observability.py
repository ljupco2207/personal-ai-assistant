from collections import deque
from contextvars import ContextVar
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Protocol
from uuid import uuid4
from time import perf_counter, time
import math

@dataclass(frozen=True)
class Span:
    trace_id: str
    span_id: str
    parent_id: str | None
    name: str
    started_at: float
    duration: float
    status: str

@dataclass(frozen=True)
class Metric:
    name: str
    kind: str
    value: float

class TelemetryExporter(Protocol):
    def export_span(self, span: Span): ...
    def export_metric(self, metric: Metric): ...
    def export_event(self, event): ...

class InMemoryTelemetryExporter:
    def __init__(self, capacity=1000):
        if capacity < 1: raise ValueError('Invalid capacity')
        self.spans = deque(maxlen=capacity)
        self.metrics = deque(maxlen=capacity)
        self.events = deque(maxlen=capacity)
    def export_span(self, span): self.spans.append(span)
    def export_metric(self, metric): self.metrics.append(metric)
    def export_event(self, event): self.events.append(event)

class _Emitter:
    def __init__(self, exporter):
        self.exporter = exporter
        self.export_failures = 0
    def emit(self, method, value):
        try: getattr(self.exporter, method)(value)
        except Exception: self.export_failures += 1

class Tracer(_Emitter):
    def __init__(self, exporter):
        super().__init__(exporter)
        self._current = ContextVar('current_span', default=None)
    @contextmanager
    def span(self, name):
        parent = self._current.get()
        trace_id, parent_id = parent if parent else (uuid4().hex, None)
        span_id = uuid4().hex
        token = self._current.set((trace_id, span_id))
        start, wall = perf_counter(), time()
        status = 'ok'
        try:
            yield span_id
        except BaseException as exc:
            import asyncio
            status = 'cancelled' if isinstance(exc, asyncio.CancelledError) else 'error'
            raise
        finally:
            self._current.reset(token)
            self.emit('export_span', Span(trace_id, span_id, parent_id, name, wall, perf_counter()-start, status))

class MetricsCollector(_Emitter):
    def record(self, name, kind, value):
        if kind not in {'counter','gauge','histogram'} or not math.isfinite(value) or (kind == 'counter' and value < 0):
            raise ValueError('Invalid metric')
        self.emit('export_metric', Metric(name, kind, value))
