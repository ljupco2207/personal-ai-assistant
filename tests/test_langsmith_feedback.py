from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4
from decimal import Decimal
import pytest
from personal_ai_assistant.integrations.langsmith.feedback import FeedbackPublisher
from personal_ai_assistant.evaluation.evaluation_core import EvaluationResult


@pytest.fixture
def enabled(monkeypatch):
    for key in ('ASSISTANT_LANGSMITH_TRACING', 'LANGSMITH_TRACING'):
        monkeypatch.setenv(key, 'true')
    monkeypatch.setenv('LANGSMITH_API_KEY', 'fake')


def test_disabled(monkeypatch):
    monkeypatch.delenv('ASSISTANT_LANGSMITH_TRACING', raising=False)
    client = Mock()
    assert FeedbackPublisher({'quality'}, client=client).evaluation(uuid4(), EvaluationResult('quality', 1)) == 0
    client.create_feedback.assert_not_called()


def test_evaluation_privacy(enabled):
    client, run = Mock(), uuid4()
    assert FeedbackPublisher({'quality'}, client=client).evaluation(run, EvaluationResult('quality', .8, 'private')) == 1
    client.create_feedback.assert_called_once_with(run_id=run, key='quality', score=.8)


def test_unapproved(enabled):
    client = Mock()
    with pytest.raises(ValueError):
        FeedbackPublisher(client=client).evaluation(uuid4(), EvaluationResult('private', 1))
    client.create_feedback.assert_not_called()


def test_usage(enabled):
    client, run = Mock(), uuid4()
    usage = SimpleNamespace(input_tokens=20, output_tokens=10, calls=2, cost=Decimal('.01'), private='secret')
    assert FeedbackPublisher(client=client).usage(run, usage) == 4
    assert {c.kwargs['key']: c.kwargs['score'] for c in client.create_feedback.call_args_list} == dict(input_tokens=20, output_tokens=10, model_calls=2, cost_usd=.01)


def test_invalid_usage(enabled):
    client = Mock()
    with pytest.raises(ValueError):
        FeedbackPublisher(client=client).usage(uuid4(), SimpleNamespace(input_tokens=-1, output_tokens=0, calls=0, cost=0))
    client.create_feedback.assert_not_called()
