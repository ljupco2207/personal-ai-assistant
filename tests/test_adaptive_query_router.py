import asyncio
import pytest
from personal_ai_assistant.capstone.models import Message, Role
from personal_ai_assistant.rag.adaptive_query_router import AdaptiveQueryRouter, ClassifiedStrategy, RoutingSource
from personal_ai_assistant.rag.query_transformation import QueryStrategy


class Provider:
    def __init__(self, fail=False, delay=0):
        self.calls = 0
        self.fail = fail
        self.delay = delay

    async def generate_structured(self, messages, response_model):
        self.calls += 1
        assert response_model is ClassifiedStrategy
        await asyncio.sleep(self.delay)
        if self.fail:
            raise RuntimeError('private payload')
        return response_model(strategy=QueryStrategy.EXPANSION)


@pytest.mark.parametrize('query,expected', [
    ('What is Docling?', QueryStrategy.DIRECT),
    ('Compare OCR and layout', QueryStrategy.DECOMPOSITION),
    ('What is OCR? What is layout?', QueryStrategy.DECOMPOSITION),
    ('Give me an overview of Docling', QueryStrategy.MULTI_QUERY),
])
def test_rules(query, expected):
    provider = Provider()
    decision = asyncio.run(AdaptiveQueryRouter(provider).route(query))
    assert decision.strategy == expected and decision.source == RoutingSource.RULE
    assert provider.calls == 0


def test_history():
    decision = asyncio.run(AdaptiveQueryRouter().route('How does it work?', history=(Message(Role.USER, 'Docling'),)))
    assert decision.strategy == QueryStrategy.REWRITE


def test_explicit():
    provider = Provider()
    decision = asyncio.run(AdaptiveQueryRouter(provider).route('Compare OCR and layout', strategy=QueryStrategy.DIRECT))
    assert decision.source == RoutingSource.EXPLICIT and decision.strategy == QueryStrategy.DIRECT
    assert provider.calls == 0


def test_llm():
    provider = Provider()
    decision = asyncio.run(AdaptiveQueryRouter(provider).route('PDF table extraction terminology'))
    assert decision.source == RoutingSource.LLM and decision.strategy == QueryStrategy.EXPANSION
    assert provider.calls == 1


def test_disabled():
    provider = Provider()
    decision = asyncio.run(AdaptiveQueryRouter(provider, enable_llm_routing=False).route('PDF terminology'))
    assert decision.strategy == QueryStrategy.DIRECT and provider.calls == 0


def test_failure(caplog):
    decision = asyncio.run(AdaptiveQueryRouter(Provider(fail=True)).route('PDF terminology'))
    assert decision.source == RoutingSource.FALLBACK and decision.strategy == QueryStrategy.DIRECT
    assert 'private payload' not in caplog.text


def test_timeout():
    decision = asyncio.run(AdaptiveQueryRouter(Provider(delay=1), timeout=.01).route('PDF terminology'))
    assert decision.source == RoutingSource.FALLBACK


def test_empty():
    with pytest.raises(ValueError):
        asyncio.run(AdaptiveQueryRouter().route(' '))


def test_cancel():
    async def run():
        task = asyncio.create_task(AdaptiveQueryRouter(Provider(delay=1)).route('PDF terminology'))
        await asyncio.sleep(.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    asyncio.run(run())
