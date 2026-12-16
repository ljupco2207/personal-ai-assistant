"""Trace async operations without serializing their arguments or results."""
from functools import wraps
from collections.abc import Callable
from typing import Any
from .configuration import tracing_enabled



def trace_operation(name: str, *, run_type: str = 'chain',
                    status_resolver: Callable[[Any], str] | None = None):
    def decorate(operation):
        @wraps(operation)
        async def wrapped(*args, **kwargs):
            if not tracing_enabled():
                return await operation(*args, **kwargs)
            from ...observability.isolation import isolated_trace

            async def instrument(invoke):
                from langsmith import traceable
                await traceable(name=name, run_type=run_type)(invoke)()

            return await isolated_trace(lambda: operation(*args, **kwargs), instrument, status_resolver)
        return wrapped
    return decorate
