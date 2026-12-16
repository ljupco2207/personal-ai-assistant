from fastapi.testclient import TestClient
from personal_ai_assistant.api.app import create_app
from personal_ai_assistant.observability.tracing import trace_operation


def test_operation_metrics_share_api_registry(monkeypatch):
    monkeypatch.setenv('OTEL_ASSISTANT_ENABLED', 'true')
    monkeypatch.setenv('OBSERVABILITY_PROVIDER', 'none')
    app = create_app()

    @app.get('/test-operation')
    @trace_operation('test.operation')
    async def operation():
        return {'result': 'private-test-value'}

    with TestClient(app) as client:
        assert client.get('/test-operation').status_code == 200
        metrics = client.get('/metrics').text
        assert 'assistant_http_requests_total' in metrics
        assert 'assistant_operation_executions_total' in metrics
        assert 'assistant_operation_duration_milliseconds_bucket' in metrics
        assert 'assistant_operation_active' in metrics
        assert 'private-test-value' not in metrics
    assert app.state.operation_telemetry is None


def test_disabled_operation_metrics(monkeypatch):
    monkeypatch.setenv('OTEL_ASSISTANT_ENABLED', 'false')
    with TestClient(create_app()) as client:
        assert 'assistant_operation_executions_total' not in client.get('/metrics').text
