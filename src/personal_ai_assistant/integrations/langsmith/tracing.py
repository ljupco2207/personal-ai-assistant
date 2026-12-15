"""Trace async operations without serializing their arguments or results."""
from functools import wraps
from collections.abc import Callable
from typing import Any
from .configuration import tracing_enabled


_SAFE_STATUSES = frozenset({'success', 'failed', 'completed', 'timeout', 'skipped', 'cancelled', 'raised', 'unknown'})

def trace_operation(name: str, *, run_type: str = 'chain',
                    status_resolver: Callable[[Any], str] | None = None):
    def decorate(operation):
        @wraps(operation)
        async def wrapped(*args, **kwargs):
            if not tracing_enabled():
                return await operation(*args, **kwargs)
            from langsmith import traceable
            result = None
            failure = None

            @traceable(name=name, run_type=run_type)
            async def invoke():
                nonlocal result, failure
                try:
                    result = await operation(*args, **kwargs)
                except BaseException as exc:
                    # Do not export exception messages or tracebacks containing data.
                    failure = exc
                    return {'status': 'raised'}
                try:
                    if status_resolver is None:
                        status = 'failed' if getattr(result, 'is_success', True) is False else 'success'
                    else:
                        status = status_resolver(result)
                    if type(status) is not str or status not in _SAFE_STATUSES:
                        status = 'unknown'
                except Exception:
                    status = 'unknown'
                return {'status': status}

            await invoke()
            if failure is not None:
                raise failure
            return result
        return wrapped
    return decorate
