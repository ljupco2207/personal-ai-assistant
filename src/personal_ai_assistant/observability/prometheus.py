"""Bridge scoped operation metrics into the API's existing registry."""
from .telemetry import Telemetry


def prometheus_telemetry(registry):
    from opentelemetry.exporter.prometheus import PrometheusMetricReader
    return Telemetry(None, PrometheusMetricReader(registry=registry))


class TelemetryMiddleware:
    def __init__(self, app, state):
        self.app = app
        self.state = state

    async def __call__(self, scope, receive, send):
        runtime = getattr(self.state, 'operation_telemetry', None)
        if runtime is None or scope['type'] != 'http' or scope['path'] == '/metrics':
            return await self.app(scope, receive, send)
        with runtime.activate():
            return await self.app(scope, receive, send)
