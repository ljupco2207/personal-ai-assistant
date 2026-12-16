import asyncio
import sys
from contextlib import contextmanager
from types import SimpleNamespace
import pytest
from personal_ai_assistant.observability.tracing import trace_operation
from personal_ai_assistant.observability.configuration import selected_provider


@pytest.fixture
def records(monkeypatch):
    events = []
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "fake")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "fake")
    monkeypatch.setenv("ASSISTANT_LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "fake")
    @contextmanager
    def observation(**kwargs):
        record = ["langfuse", kwargs, None]
        events.append(record)
        yield SimpleNamespace(update=lambda **data: record.__setitem__(2, data))
    def traceable(**kwargs):
        def decorate(fn):
            async def invoke(*args, **kw):
                assert not args and not kw
                record = ["langsmith", kwargs, None]
                events.append(record)
                record[2] = {"output": await fn()}
            return invoke
        return decorate
    monkeypatch.setitem(sys.modules, "langfuse", SimpleNamespace(get_client=lambda: SimpleNamespace(start_as_current_observation=observation)))
    monkeypatch.setitem(sys.modules, "langsmith", SimpleNamespace(traceable=traceable))
    return events


@pytest.mark.parametrize("provider", ["langsmith", "langfuse", "none"])
def test_switch(monkeypatch, records, provider):
    monkeypatch.setenv("OBSERVABILITY_PROVIDER", provider)
    @trace_operation("child")
    async def child(value):
        return value
    @trace_operation("parent")
    async def parent(value):
        return await child(value)
    assert asyncio.run(parent("private")) == "private"
    assert [r[0] for r in records] == ([] if provider == "none" else [provider, provider])
    assert all(r[2] == {"output": {"status": "success"}} for r in records)
    assert "private" not in repr(records)


@pytest.mark.parametrize("error", [ValueError("private"), asyncio.CancelledError()])
def test_langfuse_failure(monkeypatch, records, error):
    monkeypatch.setenv("OBSERVABILITY_PROVIDER", "langfuse")
    @trace_operation("failure")
    async def run():
        raise error
    with pytest.raises(type(error)) as caught:
        asyncio.run(run())
    assert caught.value is error
    assert records[0][2] == {"output": {"status": "raised"}}


def test_default_and_invalid(monkeypatch):
    monkeypatch.delenv("OBSERVABILITY_PROVIDER", raising=False)
    assert selected_provider() == "langsmith"
    monkeypatch.setenv("OBSERVABILITY_PROVIDER", "invalid")
    with pytest.raises(ValueError):
        selected_provider()


def test_missing_credentials(monkeypatch, records):
    monkeypatch.setenv("OBSERVABILITY_PROVIDER", "langfuse")
    monkeypatch.delenv("LANGFUSE_SECRET_KEY")
    @trace_operation("demo")
    async def run():
        return 42
    assert asyncio.run(run()) == 42
    assert records == []


def test_status_filter(monkeypatch, records):
    monkeypatch.setenv("OBSERVABILITY_PROVIDER", "langfuse")
    @trace_operation("demo", status_resolver=lambda result: result)
    async def run():
        return "private"
    assert asyncio.run(run()) == "private"
    assert records[0][2] == {"output": {"status": "unknown"}}
