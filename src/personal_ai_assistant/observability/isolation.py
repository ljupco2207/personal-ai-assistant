"""Fail open for SDK errors without replaying business operations."""
import logging

logger = logging.getLogger(__name__)


def report_failure():
    # Never include exception text, traceback, arguments or results.
    try:
        logger.warning('Observability operation failed')
    except Exception:
        pass


async def isolated_trace(operation, instrument, status_resolver):
    started = False
    finished = False
    result = None
    failure = None

    async def invoke():
        nonlocal started, finished, result, failure
        if not started:
            started = True
            try:
                result = await operation()
            except BaseException as exc:
                failure = exc
            finally:
                finished = True
        from .status import resolve_status
        return {'status': 'raised' if failure is not None else resolve_status(result, status_resolver)}

    try:
        await instrument(invoke)
    except Exception:
        report_failure()
    if not started:
        return await operation()
    if not finished:
        raise RuntimeError('Tracing SDK did not await operation completion')
    if failure is not None:
        raise failure
    return result
