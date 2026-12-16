"""Metadata-only Langfuse spans using the official SDK."""
from functools import wraps
import os


def trace_operation(name, *, run_type="chain", status_resolver=None):
    def decorate(operation):
        @wraps(operation)
        async def wrapped(*args, **kwargs):
            if not all(os.getenv(key, "").strip() for key in
                       ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")):
                return await operation(*args, **kwargs)
            from ...observability.isolation import isolated_trace

            async def instrument(invoke):
                from langfuse import get_client
                with get_client().start_as_current_observation(as_type="span", name=name) as span:
                    span.update(output=await invoke())

            return await isolated_trace(lambda: operation(*args, **kwargs), instrument, status_resolver)
        return wrapped
    return decorate
