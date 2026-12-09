"""Single-process HTTP telemetry; no request bodies or credentials are collected."""
from time import perf_counter
from uuid import uuid4
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram
from personal_ai_assistant.capstone.observability import current_run_id, log_event


class APIMetrics:
    def __init__(self):
        self.registry = CollectorRegistry()
        self.requests = Counter('assistant_http_requests_total', 'HTTP requests', ['method', 'route', 'status'], registry=self.registry)
        self.duration = Histogram('assistant_http_duration_seconds', 'Full ASGI request duration', ['method', 'route'], registry=self.registry)
        self.active = Gauge('assistant_active_requests', 'Active HTTP requests', registry=self.registry)
        self.streams = Counter('assistant_stream_outcomes_total', 'Stream terminal outcomes', ['outcome'], registry=self.registry)
        self.first_delta = Histogram('assistant_stream_first_delta_seconds', 'Time from request start to first SSE delta sent', registry=self.registry)


class MonitoringMiddleware:
    def __init__(self, app, metrics):
        self.app, self.metrics = app, metrics

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http' or scope['path'] == '/metrics':
            return await self.app(scope, receive, send)
        request_id = uuid4().hex
        token = current_run_id.set(request_id)
        start = perf_counter()
        status = 'none'
        outcome = None
        first = True
        streaming = False
        self.metrics.active.inc()

        async def observed_send(message):
            nonlocal status, outcome, first, streaming
            if message['type'] == 'http.response.start':
                status = str(message['status'])
                headers = [(k,v) for k,v in message.get('headers', []) if k.lower() != b'x-request-id']
                streaming = any(k.lower() == b'content-type' and v.startswith(b'text/event-stream') for k,v in headers)
                message = {**message, 'headers': headers + [(b'x-request-id', request_id.encode())]}
            await send(message)
            if streaming and message['type'] == 'http.response.body':
                # Our SSE generator emits exactly one complete event per ASGI chunk.
                body = message.get('body', b'')
                if body.startswith(b'event: delta\n') and first:
                    self.metrics.first_delta.observe(perf_counter()-start)
                    first = False
                elif body.startswith(b'event: done\n'):
                    outcome = 'completed'
                elif body.startswith(b'event: error\n'):
                    outcome = 'failed'

        try:
            await self.app(scope, receive, observed_send)
        finally:
            elapsed = perf_counter()-start
            route = getattr(scope.get('route'), 'path', 'unmatched')
            if route is None:
                route = 'unmatched'
            method = scope['method'] if scope['method'] in {'GET','POST','PUT','PATCH','DELETE','HEAD','OPTIONS'} else 'OTHER'
            try:
                self.metrics.active.dec()
                self.metrics.requests.labels(method, route, status).inc()
                self.metrics.duration.labels(method, route).observe(elapsed)
                if streaming:
                    self.metrics.streams.labels(outcome or 'incomplete').inc()
                log_event('http_request_finished', request_id=request_id, http_method=method, http_route=route, http_status=status, duration_ms=round(elapsed*1000, 2), stream_outcome=(outcome or 'incomplete') if streaming else None)
            finally:
                current_run_id.reset(token)
