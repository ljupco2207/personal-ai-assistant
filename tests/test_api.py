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
from personal_ai_assistant.api.app import create_app as real_create_app
from personal_ai_assistant.capstone.models import AssistantResponse, Message, Role
from personal_ai_assistant.capstone.service import AssistantService
from personal_ai_assistant.capstone.exceptions import ProviderError, StorageError


class Storage:
    def __init__(self):
        self.messages = []
    async def load(self):
        return self.messages.copy()
    async def save(self, messages):
        self.messages = messages.copy()


class Provider:
    async def generate(self, messages):
        return AssistantResponse(Message(Role.ASSISTANT, str(len(messages))), "test")
    async def stream(self, messages):
        yield "test"


@pytest.fixture
def client():
    with TestClient(create_app(lambda: AssistantService(Provider(), Storage()))) as c:
        yield c


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_chat(client):
    r = client.post("/chat", json={"message": "hello"})
    assert r.status_code == 200
    assert r.json() == {"answer": "1", "model": "test"}


@pytest.mark.parametrize("body", [{}, {"message": ""}, {"message": "  "}, {"message": 42}, {"message": "x"*10001}, {"message": "ok", "user_id": "other"}])
def test_validation(client, body):
    assert client.post("/chat", json=body).status_code == 422


def test_isolation(client):
    for _ in range(2):
        assert client.post("/chat", json={"message": "hello"}).json()["answer"] == "1"


def test_unconfigured():
    with TestClient(create_app()) as c:
        assert c.post("/chat", json={"message": "hello"}).status_code == 503


@pytest.mark.parametrize("error,status", [(ProviderError, 502), (StorageError, 503)])
def test_sanitized_errors(error, status):
    class BrokenStorage(Storage):
        async def load(self):
            raise error("private detail")
    with TestClient(create_app(lambda: AssistantService(Provider(), BrokenStorage()))) as c:
        r = c.post("/chat", json={"message": "hello"})
        assert r.status_code == status
        assert "private detail" not in r.text


def test_openapi(client):
    assert "/chat" in client.get("/openapi.json").json()["paths"]
