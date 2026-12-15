import asyncio
import sys
from types import SimpleNamespace
import pytest
from personal_ai_assistant.integrations.langsmith.tracing import trace_operation
from personal_ai_assistant.integrations.langsmith.configuration import tracing_enabled


def test_disabled(monkeypatch):
    monkeypatch.delenv('ASSISTANT_LANGSMITH_TRACING', raising=False)
    assert not tracing_enabled()
    @trace_operation('demo')
    async def run(value):
        return value
    assert asyncio.run(run('private')) == 'private'


@pytest.fixture
def recorder(monkeypatch):
    records = []
    for key in ('ASSISTANT_LANGSMITH_TRACING', 'LANGSMITH_TRACING'):
        monkeypatch.setenv(key, 'true')
    monkeypatch.setenv('LANGSMITH_API_KEY', 'fake')
    def traceable(**options):
        def decorate(fn):
            async def invoke(*args, **kwargs):
                record = [options, args, kwargs, None]
                records.append(record)
                record[3] = await fn(*args, **kwargs)
                return record[3]
            return invoke
        return decorate
    monkeypatch.setitem(sys.modules, 'langsmith', SimpleNamespace(traceable=traceable))
    return records


def test_nested_metadata_only(recorder):
    @trace_operation('child', run_type='tool')
    async def child(value):
        return value
    @trace_operation('parent')
    async def parent(value):
        return await child(value)
    assert asyncio.run(parent('private')) == 'private'
    assert [r[0]['name'] for r in recorder] == ['parent', 'child']
    assert all(r[1:] == [(), {}, {'status': 'success'}] for r in recorder)


def test_failure_preserved(recorder):
    @trace_operation('demo')
    async def run():
        raise ValueError('private')
    with pytest.raises(ValueError, match='private'):
        asyncio.run(run())
    assert recorder[0][3] == {'status': 'raised'}


def test_cancel_preserved(recorder):
    @trace_operation('demo')
    async def run():
        raise asyncio.CancelledError()
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(run())
    assert recorder[0][3] == {'status': 'raised'}


@pytest.mark.parametrize('status,expected', [('completed','completed'), ('timeout','timeout'), ('failed','failed'), ('private','unknown')])
def test_status_resolver(recorder, status, expected):
    @trace_operation('demo', status_resolver=lambda result: result.status)
    async def run():
        return SimpleNamespace(status=status)
    assert asyncio.run(run()).status == status
    assert recorder[0][3] == {'status': expected}


def test_resolver_error_does_not_change_result(recorder):
    def resolve(result):
        raise ValueError('private')
    @trace_operation('demo', status_resolver=resolve)
    async def run():
        return 'private'
    assert asyncio.run(run()) == 'private'
    assert recorder[0][3] == {'status': 'unknown'}
