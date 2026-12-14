"""Opt-in unified application endpoints using existing authenticated session leases."""
import asyncio
from dataclasses import asdict
from typing import Annotated
from uuid import uuid4
import anyio
from fastapi import Depends, HTTPException
from ..application import ApplicationRequest, ExecutionContext, ExecutionMode, ScopedSession
from ..capstone.exceptions import ProviderError, StorageError, ProviderRateLimitError
from ..capstone.observability import current_run_id
from ..routing import RoutingRequirements
from .schemas import ApplicationChatRequest
from .app import _event, _SessionStreamingResponse


class ApplicationAPI:
    def __init__(self, application, *, session_scope=None, timeout=150):
        self.application = application
        self.session_scope = session_scope or (lambda session: ScopedSession(session.owner, session.service.storage))
        self.timeout = timeout

    def context(self, owner):
        # Default deny cloud; no client-controlled policy fields.
        return ExecutionContext(current_run_id.get() or uuid4().hex, owner,
                                asyncio.get_running_loop().time() + self.timeout, RoutingRequirements())

    def registration(self, session):
        scope = self.session_scope(session)
        if scope.principal_id != session.owner:
            raise PermissionError('Invalid session scope')
        return self.application.contexts.scoped_registration(session.id, scope)


def install_application_routes(app, api, identity, lookup, release):
    def request_for(body):
        return ApplicationRequest(body.message, body.session_id, ExecutionMode(body.mode), body.workflow_id)

    @app.post('/application/execute')
    async def execute(body: ApplicationChatRequest, owner: Annotated[str, Depends(identity)]):
        session = await lookup(owner, body.session_id, acquire=True)
        try:
            with api.registration(session):
                return asdict(await api.application.execute(request_for(body), api.context(owner)))
        except PermissionError:
            raise HTTPException(403, 'Operation denied') from None
        except TimeoutError:
            raise HTTPException(504, 'Execution deadline exceeded') from None
        except ProviderRateLimitError:
            raise HTTPException(429, 'Provider rate limited') from None
        except (ProviderError, StorageError):
            raise HTTPException(503, 'Application execution unavailable') from None
        finally:
            release(session)

    async def events(body, session, context):
        yield _event('started', {'request_id': context.request_id})
        try:
            with api.registration(session):
                stream = api.application.stream(request_for(body), context)
                try:
                    async for chunk in stream:
                        yield _event('delta', {'text': chunk})
                finally:
                    with anyio.CancelScope(shield=True):
                        await stream.aclose()
        except TimeoutError:
            yield _event('error', {'code': 'deadline_exceeded'})
        except PermissionError:
            yield _event('error', {'code': 'operation_denied'})
        except ProviderError:
            yield _event('error', {'code': 'generation_failed'})
        except StorageError:
            yield _event('error', {'code': 'storage_failed'})
        except Exception:
            yield _event('error', {'code': 'internal_error'})
        else:
            yield _event('done', {'status': 'completed'})

    @app.post('/application/stream')
    async def stream(body: ApplicationChatRequest, owner: Annotated[str, Depends(identity)]):
        if body.mode != 'chat':
            raise HTTPException(422, 'Only chat supports token streaming')
        session = await lookup(owner, body.session_id, acquire=True)
        return _SessionStreamingResponse(session, release, events(body, session, api.context(owner)),
            media_type='text/event-stream', headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})
