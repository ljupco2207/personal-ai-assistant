"""Dispatch existing async tracing decorators without exposing business data."""
from functools import wraps
from .configuration import selected_provider
from .telemetry import observe


def trace_operation(name, *, run_type="chain", status_resolver=None):
    def decorate(operation):
        @wraps(operation)
        async def wrapped(*args, **kwargs):
            async def invoke():
                provider = selected_provider()
                if provider == "none":
                    return await operation(*args, **kwargs)
                if provider == "langsmith":
                    from ..integrations.langsmith.tracing import trace_operation as adapter
                else:
                    from ..integrations.langfuse.tracing import trace_operation as adapter
                return await adapter(name, run_type=run_type,
                                     status_resolver=status_resolver)(operation)(*args, **kwargs)
            return await observe(name, invoke, status_resolver)
        return wrapped
    return decorate
