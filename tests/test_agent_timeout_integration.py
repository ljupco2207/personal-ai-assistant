import asyncio
import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import BaseModel
from personal_ai_assistant.capstone.agent import Agent, AgentTimeoutError
from personal_ai_assistant.capstone.conversation import Conversation
from personal_ai_assistant.capstone.tool_registry import Tool, ToolRegistry
from personal_ai_assistant.capstone.tool_permissions import ToolPermission, ToolPermissionPolicy

SHORT = 0.1
LONG = 30.0
GUARD = 5.0

class EmptyArguments(BaseModel):
    pass


def block(name, id='tool_1'):
    return SimpleNamespace(type='tool_use', name=name, id=id, input={})


def tool_response(*blocks):
    return SimpleNamespace(stop_reason='tool_use', content=list(blocks))


def final_response(text='Completed'):
    return SimpleNamespace(stop_reason='end_turn', content=[SimpleNamespace(type='text', text=text)])


def register(registry, name, handler, timeout=LONG, parallel=True):
    registry.register(Tool(name=name, description=f'Test {name}', args_model=EmptyArguments,
                           handler=handler, timeout_seconds=timeout, parallel_safe=parallel,
                           deduplicate=False))


def make_agent(registry, permissions, responses, run_timeout=LONG, approval_timeout=LONG, approval=None):
    client = Mock()
    captured = []
    iterator = iter(responses)
    async def create(**kwargs):
        captured.append(deepcopy(kwargs['messages']))
        return next(iterator)
    client.messages.create = AsyncMock(side_effect=create)
    agent = Agent(client=client, registry=registry, permission_policy=ToolPermissionPolicy(permissions),
                  approval_handler=approval, approval_timeout_seconds=approval_timeout,
                  run_timeout_seconds=run_timeout)
    return agent, client, captured


def waiting_handler(started=None, cleaned=None):
    async def handler(arguments):
        if started is not None:
            started.set()
        try:
            await asyncio.Event().wait()
        finally:
            if cleaned is not None:
                cleaned.set()
    return handler


def assert_error(result, code):
    assert result['is_error'] is True
    assert json.loads(result['content'])['error']['code'] == code


@pytest.mark.asyncio
async def test_tool_timeout_does_not_stop_agent():
    registry = ToolRegistry()
    register(registry, 'slow', waiting_handler(), timeout=SHORT)
    agent, client, captured = make_agent(registry, {'slow': ToolPermission.AUTO},
        [tool_response(block('slow')), final_response('Tool timed out')])
    assert await asyncio.wait_for(agent.run('Run tool'), GUARD) == 'Tool timed out'
    assert client.messages.create.await_count == 2
    result = captured[1][-1]['content'][0]
    assert result['tool_use_id'] == 'tool_1'
    assert_error(result, 'TOOL_TIMEOUT')


@pytest.mark.asyncio
async def test_agent_deadline_during_tool_execution():
    started, cleaned = asyncio.Event(), asyncio.Event()
    registry = ToolRegistry()
    register(registry, 'slow', waiting_handler(started, cleaned))
    agent, client, _ = make_agent(registry, {'slow': ToolPermission.AUTO},
        [tool_response(block('slow'))], run_timeout=SHORT)
    with pytest.raises(AgentTimeoutError):
        await asyncio.wait_for(agent.run('Run tool'), GUARD)
    assert started.is_set() and cleaned.is_set()
    assert client.messages.create.await_count == 1


@pytest.mark.asyncio
async def test_approval_timeout_does_not_stop_agent():
    approval = Mock()
    approval.approve = waiting_handler()
    handler = AsyncMock(return_value={'success': True})
    registry = ToolRegistry()
    register(registry, 'sensitive', handler, parallel=False)
    agent, client, captured = make_agent(registry, {'sensitive': ToolPermission.APPROVAL},
        [tool_response(block('sensitive')), final_response('Approval expired')],
        approval_timeout=SHORT, approval=approval)
    assert await asyncio.wait_for(agent.run('Run tool'), GUARD) == 'Approval expired'
    handler.assert_not_awaited()
    assert client.messages.create.await_count == 2
    assert_error(captured[1][-1]['content'][0], 'TOOL_APPROVAL_TIMEOUT')


@pytest.mark.asyncio
async def test_agent_deadline_during_approval():
    started, cleaned = asyncio.Event(), asyncio.Event()
    approval = Mock()
    approval.approve = waiting_handler(started, cleaned)
    handler = AsyncMock(return_value={'success': True})
    registry = ToolRegistry()
    register(registry, 'sensitive', handler, parallel=False)
    agent, client, _ = make_agent(registry, {'sensitive': ToolPermission.APPROVAL},
        [tool_response(block('sensitive'))], run_timeout=SHORT, approval=approval)
    with pytest.raises(AgentTimeoutError):
        await asyncio.wait_for(agent.run('Run tool'), GUARD)
    assert started.is_set() and cleaned.is_set()
    handler.assert_not_awaited()
    assert client.messages.create.await_count == 1


@pytest.mark.asyncio
async def test_parallel_tool_timeout_is_isolated():
    registry = ToolRegistry()
    fast = AsyncMock(return_value={'value': 42})
    register(registry, 'slow', waiting_handler(), timeout=SHORT)
    register(registry, 'fast', fast)
    agent, client, captured = make_agent(registry, {'slow': ToolPermission.AUTO, 'fast': ToolPermission.AUTO},
        [tool_response(block('slow'), block('fast', 'tool_2')), final_response('Partial success')])
    assert await asyncio.wait_for(agent.run('Run both'), GUARD) == 'Partial success'
    fast.assert_awaited_once()
    assert client.messages.create.await_count == 2
    slow_result, fast_result = captured[1][-1]['content']
    assert slow_result['tool_use_id'] == 'tool_1'
    assert fast_result['tool_use_id'] == 'tool_2'
    assert_error(slow_result, 'TOOL_TIMEOUT')
    assert not fast_result.get('is_error', False)
    assert json.loads(fast_result['content']) == {'value': 42}


@pytest.mark.asyncio
async def test_agent_timeout_cancels_parallel_tools():
    registry = ToolRegistry()
    started = [asyncio.Event(), asyncio.Event()]
    cleaned = [asyncio.Event(), asyncio.Event()]
    for i, name in enumerate(('first', 'second')):
        register(registry, name, waiting_handler(started[i], cleaned[i]))
    agent, client, _ = make_agent(registry, {'first': ToolPermission.AUTO, 'second': ToolPermission.AUTO},
        [tool_response(block('first'), block('second', 'tool_2'))], run_timeout=SHORT)
    with pytest.raises(AgentTimeoutError):
        await asyncio.wait_for(agent.run('Run both'), GUARD)
    assert all(event.is_set() for event in started + cleaned)
    assert client.messages.create.await_count == 1


@pytest.mark.asyncio
async def test_external_agent_cancellation():
    started, cleaned = asyncio.Event(), asyncio.Event()
    registry = ToolRegistry()
    register(registry, 'slow', waiting_handler(started, cleaned))
    agent, client, _ = make_agent(registry, {'slow': ToolPermission.AUTO}, [tool_response(block('slow'))])
    task = asyncio.create_task(agent.run('Run tool'))
    try:
        await asyncio.wait_for(started.wait(), GUARD)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, GUARD)
        assert task.cancelled() and cleaned.is_set()
        assert client.messages.create.await_count == 1
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_timeout_after_successful_tool_preserves_history():
    registry = ToolRegistry()
    handler = AsyncMock(return_value={'created': True})
    register(registry, 'create_resource', handler, parallel=False)
    agent, client, _ = make_agent(registry, {'create_resource': ToolPermission.AUTO}, [], run_timeout=SHORT)
    count = 0
    async def create(**kwargs):
        nonlocal count
        count += 1
        if count == 1:
            return tool_response(block('create_resource'))
        await asyncio.Event().wait()
    client.messages.create.side_effect = create
    conversation = Conversation()
    conversation.messages = [{'role': 'user', 'content': 'Previous question'},
                             {'role': 'assistant', 'content': 'Previous answer'}]
    original = deepcopy(conversation.messages)
    with pytest.raises(AgentTimeoutError):
        await asyncio.wait_for(agent.run('Create resource', conversation), GUARD)
    assert conversation.messages == original
    handler.assert_awaited_once()
    assert count == 2
