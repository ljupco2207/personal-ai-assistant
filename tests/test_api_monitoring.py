import logging
from fastapi.testclient import TestClient
from personal_ai_assistant.api.app import create_app
from personal_ai_assistant.capstone.observability import current_run_id
from test_api_streaming import TestClient as AuthClient, create_app as auth_app, Provider, Storage
from personal_ai_assistant.capstone.service import AssistantService


def test_request_id_and_metrics(caplog):
    with caplog.at_level(logging.INFO), TestClient(create_app()) as c:
        a, b = c.get('/health'), c.get('/health')
        assert a.headers['x-request-id'] != b.headers['x-request-id']
        assert 'assistant_http_requests_total{method="GET",route="/health",status="200"} 2.0' in c.get('/metrics').text
        assert any(getattr(r,'request_id',None)==a.headers['x-request-id'] for r in caplog.records)
    assert current_run_id.get() is None


def test_unmatched_path_not_labelled():
    with TestClient(create_app()) as c:
        c.get('/private-unique-value')
        text = c.get('/metrics').text
        assert 'private-unique-value' not in text
        assert 'route="unmatched"' in text
        assert 'assistant_active_requests 0.0' in text


def test_stream_success():
    with AuthClient(auth_app(lambda: AssistantService(Provider(), Storage()))) as c:
        assert c.post('/chat/stream', json={'message':'hi'}).status_code == 200
        text = c.get('/metrics').text
        assert 'assistant_stream_outcomes_total{outcome="completed"} 1.0' in text
        assert 'assistant_stream_first_delta_seconds_count 1.0' in text


def test_stream_failure():
    with AuthClient(auth_app(lambda: AssistantService(Provider(RuntimeError('secret')), Storage()))) as c:
        assert c.post('/chat/stream', json={'message':'hi'}).status_code == 200
        text = c.get('/metrics').text
        assert 'assistant_stream_outcomes_total{outcome="failed"} 1.0' in text
        assert 'secret' not in text


def test_registry_isolation():
    with TestClient(create_app()) as a, TestClient(create_app()) as b:
        a.get('/health')
        assert 'route="/health"' not in b.get('/metrics').text
