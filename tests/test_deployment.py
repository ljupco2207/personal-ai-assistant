"""Static deployment contracts; runtime smoke checks live in CI."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_real_api_image():
    dockerfile = (ROOT / 'Dockerfile').read_text()
    assert 'COPY examples/production_api_demo.py' in dockerfile
    assert '"examples.production_api_demo:app"' in dockerfile
    assert 'USER assistant' in dockerfile
    assert '"--workers", "1"' in dockerfile


def test_persistent_workflow_path():
    compose = (ROOT / 'compose.yaml').read_text()
    assert 'ASSISTANT_WORKFLOW_DB: /app/state/workflows.db' in compose
    assert 'workflow_data:/app/state' in compose
    assert '  workflow_data:' in compose
    assert 'host.docker.internal:11434' in compose


def test_ci_gates():
    workflow = (ROOT / '.github/workflows/ci.yml').read_text()
    assert 'uv sync --locked' in workflow
    assert 'pytest -q' in workflow
    assert 'application_evaluation_demo.py' in workflow
    assert 'needs: verify' in workflow
    assert 'docker compose up' in workflow
    assert 'docker compose down -v' in workflow
