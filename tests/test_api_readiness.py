from types import SimpleNamespace
from fastapi.testclient import TestClient
from personal_ai_assistant.api.app import create_app
from personal_ai_assistant.api.authentication import JWTVerifier


class DatabaseProbe:
    def __init__(self, fail=False):
        self.fail = fail
        self.calls = 0

    async def check_ready(self):
        self.calls += 1
        if self.fail:
            raise RuntimeError('private connection details')

    async def close(self):
        pass


def test_unconfigured():
    with TestClient(create_app()) as client:
        assert client.get('/health').status_code == 200
        assert client.get('/ready').status_code == 503


def test_ready():
    db = DatabaseProbe()
    with TestClient(create_app(verifier=JWTVerifier('x'*32, 'test', 'api'), session_manager=SimpleNamespace(database=db))) as client:
        assert client.get('/ready').json() == {'status': 'ready'}
        assert db.calls == 1


def test_database_failure():
    with TestClient(create_app(verifier=JWTVerifier('x'*32, 'test', 'api'), session_manager=SimpleNamespace(database=DatabaseProbe(True)))) as client:
        response = client.get('/ready')
        assert response.status_code == 503
        assert response.json() == {'status': 'unready'}
        assert client.get('/health').status_code == 200
