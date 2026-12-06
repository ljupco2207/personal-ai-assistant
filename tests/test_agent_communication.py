import asyncio
from dataclasses import FrozenInstanceError, replace
import pytest
from personal_ai_assistant.multi_agent import (
    AgentMessage, MessageType, InMemoryMessageTransport,
    AgentRequest, AgentResult, AgentStatus,
)


def message():
    return AgentMessage('workflow', 'request', 'supervisor', 'research', MessageType.FEEDBACK, {'nested': [{'value': 1}]})


def test_roundtrip():
    m = message()
    assert AgentMessage.from_json(m.to_json()) == m


def test_immutable():
    original = {'nested': [{'value': 1}]}
    m = replace(message(), payload=original)
    original['nested'][0]['value'] = 2
    assert m.payload['nested'][0]['value'] == 1
    with pytest.raises(TypeError):
        m.payload['nested'][0]['value'] = 3
    with pytest.raises(FrozenInstanceError):
        m.sender = 'other'


@pytest.mark.parametrize('field', ['workflow_id','correlation_id','sender','recipient','message_id'])
def test_invalid_id(field):
    with pytest.raises(ValueError):
        replace(message(), **{field: ' '})


@pytest.mark.parametrize('payload', [{'x': float('nan')}, {'x': object()}, {1: 'bad'}, []])
def test_invalid_payload(payload):
    with pytest.raises(ValueError):
        replace(message(), payload=payload)


@pytest.mark.parametrize('status', list(AgentStatus))
def test_result_correlation(status):
    req = AgentRequest('Research')
    m = AgentMessage.for_request('w', 'supervisor', 'research', req)
    result = AgentResult(req.request_id, 'research', status, 1.0, output='done' if status == AgentStatus.SUCCESS else None, error_code=None if status == AgentStatus.SUCCESS else 'failure')
    response = AgentMessage.for_result(m, result)
    assert response.correlation_id == req.request_id
    assert response.workflow_id == m.workflow_id
    assert response.message_id != m.message_id
    assert response.recipient == m.sender
    assert response.message_type == (MessageType.TASK_RESULT if result.is_success else MessageType.ERROR)
    with pytest.raises(ValueError):
        AgentMessage.for_result(m, replace(result, request_id='wrong'))


@pytest.mark.asyncio
async def test_fifo_isolation():
    bus = InMemoryMessageTransport(('supervisor','research','coding'))
    first, second = message(), message()
    await bus.send(first)
    await bus.send(second)
    with pytest.raises(TimeoutError):
        await bus.receive('coding', .01)
    assert await bus.receive('research') == first
    assert await bus.receive('research') == second


@pytest.mark.asyncio
async def test_capacity():
    bus = InMemoryMessageTransport(('supervisor','research'), capacity=1)
    await bus.send(message())
    with pytest.raises(asyncio.QueueFull):
        await bus.send(message())


@pytest.mark.asyncio
async def test_unknown():
    bus = InMemoryMessageTransport(('supervisor',))
    with pytest.raises(ValueError):
        await bus.send(message())
    with pytest.raises(ValueError):
        await bus.receive('unknown')


@pytest.mark.asyncio
async def test_cancel_receive():
    bus = InMemoryMessageTransport(('supervisor','research'))
    task = asyncio.create_task(bus.receive('research'))
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    m = message()
    await bus.send(m)
    assert await bus.receive('research') == m
