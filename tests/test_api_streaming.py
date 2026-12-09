import asyncio
import json

import pytest
from fastapi.testclient import TestClient as BaseClient
from personal_ai_assistant.api.authentication import JWTVerifier
import jwt
import time

VERIFIER = JWTVerifier("x" * 32, "test", "api")
def create_app(factory=None):
    return real_create_app(factory, verifier=VERIFIER)

class TestClient(BaseClient):
    def post(self, url, **kwargs):
        now = int(time.time())
        self.headers["Authorization"] = "Bearer " + jwt.encode({"sub":"test", "iss":"test", "aud":"api", "iat":now, "exp":now+60}, VERIFIER.secret, algorithm="HS256")
        if url in ("/chat", "/chat/stream"):
            session = super().post("/sessions")
            body = kwargs.get("json", {}).copy()
            body["session_id"] = session.json().get("session_id", "unconfigured")
            kwargs["json"] = body
        return super().post(url, **kwargs)
from personal_ai_assistant.api.app import create_app as real_create_app, stream_events, _ClosingStreamingResponse
from personal_ai_assistant.capstone.service import AssistantService
from personal_ai_assistant.capstone.models import Message, Role
from personal_ai_assistant.capstone.exceptions import ProviderError, StorageError


class Storage:
    def __init__(self):
        self.messages = []
    async def load(self):
        return self.messages.copy()
    async def save(self, messages):
        self.messages = messages.copy()


class Provider:
    def __init__(self, error=None):
        self.error = error
        self.closed = False
        self.messages = None
    async def stream(self, messages):
        self.messages = messages
        try:
            yield 'Hello\n世界'
            if self.error:
                raise self.error
            yield ''
            yield ' world'
        finally:
            self.closed = True


def parse(text):
    return [(a.removeprefix('event: '), json.loads(b.removeprefix('data: ')))
            for a, b in (frame.splitlines() for frame in text.strip().split('\n\n'))]


def test_success():
    p, s = Provider(), Storage()
    with TestClient(create_app(lambda: AssistantService(p, s))) as c:
        r = c.post('/chat/stream', json={'message': 'hi'})
    assert r.status_code == 200
    assert r.headers['content-type'].startswith('text/event-stream')
    assert r.headers['x-accel-buffering'] == 'no'
    assert parse(r.text) == [('started', {'status':'started'}), ('delta', {'text':'Hello\n世界'}), ('delta', {'text':' world'}), ('done', {'status':'completed'})]
    assert s.messages[-1].content == 'Hello\n世界 world'
    assert p.closed


@pytest.mark.parametrize('body', [{}, {'message':''}, {'message':' '}, {'message':123}, {'message':'ok','user_id':'x'}])
def test_invalid(body):
    with TestClient(create_app(lambda: AssistantService(Provider(), Storage()))) as c:
        assert c.post('/chat/stream', json=body).status_code == 422


def test_unconfigured():
    with TestClient(create_app()) as c:
        assert c.post('/chat/stream', json={'message':'hi'}).status_code == 503


@pytest.mark.parametrize('error', [ProviderError('secret'), RuntimeError('secret')])
def test_provider_failure(error):
    s = Storage()
    with TestClient(create_app(lambda: AssistantService(Provider(error), s))) as c:
        r = c.post('/chat/stream', json={'message':'hi'})
    assert r.status_code == 200
    assert parse(r.text)[-1] == ('error', {'code':'generation_failed'})
    assert 'secret' not in r.text and 'event: done' not in r.text
    assert not s.messages


def test_storage_failure():
    class Broken(Storage):
        async def save(self, messages):
            raise StorageError('secret')
    with TestClient(create_app(lambda: AssistantService(Provider(), Broken()))) as c:
        r = c.post('/chat/stream', json={'message':'hi'})
    assert parse(r.text)[-1] == ('error', {'code':'storage_failed'})
    assert 'secret' not in r.text


@pytest.mark.asyncio
async def test_close():
    p, s = Provider(), Storage()
    events = stream_events(AssistantService(p, s), 'hi')
    await anext(events)
    await anext(events)
    await events.aclose()
    assert p.closed and not s.messages


@pytest.mark.asyncio
async def test_system_prompt():
    p, s = Provider(), Storage()
    service = AssistantService(p, s, 'system')
    assert [x async for x in service.stream_message('hi')]
    assert p.messages[0] == Message(Role.SYSTEM, 'system')
    assert all(m.role != Role.SYSTEM for m in s.messages)


@pytest.mark.asyncio
async def test_cancel_during_send():
    p, s = Provider(), Storage()
    response = _ClosingStreamingResponse(stream_events(AssistantService(p, s), 'hi'))
    async def send(event):
        if b'event: delta' in event.get('body', b''):
            raise asyncio.CancelledError
    with pytest.raises(asyncio.CancelledError):
        await response.stream_response(send)
    assert p.closed and not s.messages


def test_openapi():
    with TestClient(create_app()) as c:
        assert 'text/event-stream' in c.get('/openapi.json').json()['paths']['/chat/stream']['post']['responses']['200']['content']
