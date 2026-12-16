from collections.abc import Callable, AsyncIterator
import json
import inspect
import os
from contextlib import asynccontextmanager

import anyio
from fastapi.responses import StreamingResponse
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from personal_ai_assistant.capstone.exceptions import ProviderError, StorageError
from personal_ai_assistant.capstone.service import AssistantService
from .schemas import SessionChatRequest, ChatResponse, SessionResponse
from .authentication import JWTVerifier
from .session_manager import SessionManager
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
import jwt
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
from fastapi.responses import Response
from .monitoring import APIMetrics, MonitoringMiddleware


def _event(name: str, data: dict[str, str]) -> str:
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def stream_events(service: AssistantService, message: str) -> AsyncIterator[str]:
    yield _event("started", {"status": "started"})
    stream = service.stream_message(message)
    try:
        try:
            async for chunk in stream:
                if chunk:
                    yield _event("delta", {"text": chunk})
        finally:
            # Shield cleanup from ASGI cancellation, not generation itself.
            with anyio.CancelScope(shield=True):
                await stream.aclose()
    except ProviderError:
        yield _event("error", {"code": "generation_failed"})
    except StorageError:
        yield _event("error", {"code": "storage_failed"})
    except Exception:
        yield _event("error", {"code": "internal_error"})
    else:
        yield _event("done", {"status": "completed"})


class _ClosingStreamingResponse(StreamingResponse):
    async def stream_response(self, send):
        try:
            await super().stream_response(send)
        finally:
            with anyio.CancelScope(shield=True):
                await self.body_iterator.aclose()


def create_app(service_factory: Callable[[], AssistantService] | None = None,
               *, verifier: JWTVerifier | None = None, session_manager=None, application_api=None) -> FastAPI:
    if session_manager is not None and service_factory is not None:
        raise ValueError("Choose one session manager")
    manager = session_manager if session_manager is not None else (SessionManager(service_factory) if service_factory else None)

    @asynccontextmanager
    async def lifespan(app):
        runtime = None
        if os.getenv("OTEL_ASSISTANT_ENABLED", "false").lower() == "true":
            from personal_ai_assistant.observability.prometheus import prometheus_telemetry
            runtime = prometheus_telemetry(metrics.registry)
        app.state.operation_telemetry = runtime
        try:
            yield
        finally:
            app.state.operation_telemetry = None
            try:
                if runtime is not None:
                    runtime.shutdown()
            finally:
                database = getattr(manager, "database", None)
                if database is not None:
                    await database.close()

    app = FastAPI(title="Personal AI Assistant", version="0.2.0", lifespan=lifespan)

    metrics = APIMetrics()
    app.add_middleware(MonitoringMiddleware, metrics=metrics)
    app.state.metrics = metrics
    from personal_ai_assistant.observability.prometheus import TelemetryMiddleware
    app.add_middleware(TelemetryMiddleware, state=app.state)

    @app.get("/metrics", include_in_schema=False)
    async def metrics_endpoint():
        return Response(generate_latest(metrics.registry), headers={"Content-Type": CONTENT_TYPE_LATEST})

    @app.exception_handler(StorageError)
    async def storage_error(request: Request, exc: StorageError):
        return JSONResponse(status_code=503, content={"detail": "Assistant storage unavailable"})

    async def invoke(method, *args):
        result = method(*args)
        return await result if inspect.isawaitable(result) else result

    def release(session):
        if hasattr(manager, "release"):
            manager.release(session)
        else:
            session.busy = False
    bearer = HTTPBearer(auto_error=False)

    async def identity(credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]) -> str:
        if verifier is None or manager is None:
            raise HTTPException(503, "Assistant authentication or service not configured")
        if credentials is not None:
            try:
                return verifier.verify(credentials.credentials)
            except jwt.InvalidTokenError:
                pass
        raise HTTPException(401, "Invalid or missing credentials", headers={"WWW-Authenticate": "Bearer"})

    async def lookup(owner: str, session_id: str, *, acquire: bool = False):
        try:
            return await invoke(manager.acquire if acquire else manager.get, owner, session_id)
        except KeyError:
            raise HTTPException(404, "Session not found") from None
        except RuntimeError:
            raise HTTPException(409, "Session busy") from None

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready")
    async def ready():
        if verifier is None or manager is None:
            return JSONResponse(status_code=503, content={"status": "unready"})
        database = getattr(manager, "database", None)
        if database is not None:
            try:
                with anyio.fail_after(3):
                    await database.check_ready()
            except Exception:
                return JSONResponse(status_code=503, content={"status": "unready"})
        return {"status": "ready"}

    @app.post("/sessions", status_code=201, response_model=SessionResponse)
    async def create_session(owner: Annotated[str, Depends(identity)]):
        return SessionResponse(session_id=(await invoke(manager.create, owner)).id)

    @app.get("/sessions", response_model=list[SessionResponse])
    async def list_sessions(owner: Annotated[str, Depends(identity)]):
        return [SessionResponse(session_id=s.id) for s in await invoke(manager.list, owner)]

    @app.get("/sessions/{session_id}", response_model=SessionResponse)
    async def get_session(session_id: str, owner: Annotated[str, Depends(identity)]):
        return SessionResponse(session_id=(await lookup(owner, session_id)).id)

    @app.delete("/sessions/{session_id}", status_code=204)
    async def delete_session(session_id: str, owner: Annotated[str, Depends(identity)]):
        try:
            await invoke(manager.delete, owner, session_id)
        except KeyError:
            raise HTTPException(404, "Session not found") from None
        except RuntimeError:
            raise HTTPException(409, "Session busy") from None

    @app.post("/chat", response_model=ChatResponse)
    async def chat(request: SessionChatRequest, owner: Annotated[str, Depends(identity)]) -> ChatResponse:
        session = await lookup(owner, request.session_id, acquire=True)
        try:
            response = await session.service.send_message(request.message)
        except ProviderError:
            raise HTTPException(502, "Assistant provider failed") from None
        except StorageError:
            raise HTTPException(503, "Assistant storage unavailable") from None
        finally:
            release(session)
        return ChatResponse(answer=response.message.content, model=response.model_name)

    @app.post("/chat/stream", response_class=StreamingResponse,
              responses={200: {"content": {"text/event-stream": {}}}})
    async def chat_stream(request: SessionChatRequest, owner: Annotated[str, Depends(identity)]) -> StreamingResponse:
        session = await lookup(owner, request.session_id, acquire=True)
        return _SessionStreamingResponse(
            session, release, stream_events(session.service, request.message),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    if application_api is not None:
        from .application_api import install_application_routes
        install_application_routes(app, application_api, identity, lookup, release)

    return app


class _SessionStreamingResponse(_ClosingStreamingResponse):
    def __init__(self, session, release, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.session = session
        self.release = release

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.release(self.session)


app = create_app()
