"""Opt-in numeric feedback; never export evaluation explanations or payloads."""
import math
from uuid import UUID
from .configuration import tracing_enabled


class FeedbackPublisher:
    def __init__(self, approved_metrics=(), *, client=None):
        self._approved = frozenset(approved_metrics)
        self._client = client

    def _publish(self, run_id, metrics):
        if not tracing_enabled():
            return 0
        run_id = UUID(str(run_id))
        if self._client is None:
            from langsmith import Client
            self._client = Client()
        for key, score in metrics.items():
            self._client.create_feedback(run_id=run_id, key=key, score=score)
        return len(metrics)

    def evaluation(self, run_id, result):
        if result.evaluator not in self._approved:
            raise ValueError('Unapproved evaluation metric')
        if type(result.score) not in (int, float) or not math.isfinite(result.score) or not 0 <= result.score <= 1:
            raise ValueError('Invalid evaluation score')
        return self._publish(run_id, {result.evaluator: result.score})

    def usage(self, run_id, usage):
        counts = (usage.input_tokens, usage.output_tokens, usage.calls)
        if any(type(n) is not int or n < 0 for n in counts):
            raise ValueError('Invalid usage counts')
        cost = float(usage.cost)
        if not math.isfinite(cost) or cost < 0:
            raise ValueError('Invalid cost')
        return self._publish(run_id, dict(input_tokens=counts[0], output_tokens=counts[1], model_calls=counts[2], cost_usd=cost))
