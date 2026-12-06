import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock
import pytest
from personal_ai_assistant.multi_agent import (
    AgentConfig, AgentRole, AgentRegistry, AgentRequest, AgentResult, AgentStatus,
    AgentDelegator, RoutingDecision, Supervisor, WorkflowConfig, WorkflowContext,
    WorkflowStatus as S,
)


def setup(status=AgentStatus.SUCCESS, delay=0, config=None):
    async def run(request):
        await asyncio.sleep(delay)
        return AgentResult(request.request_id, 'worker', status, 1,
                           output='done' if status == AgentStatus.SUCCESS else None,
                           error_code=None if status == AgentStatus.SUCCESS else 'Failure')
    worker = SimpleNamespace(config=AgentConfig('worker', AgentRole.GENERAL, 'model', 'prompt'), run=AsyncMock(side_effect=run))
    registry = AgentRegistry()
    registry.register(worker)
    router = SimpleNamespace(route=AsyncMock(return_value=RoutingDecision('worker', 'test', 'test')))
    return Supervisor(AgentDelegator(registry, router), config), worker


@pytest.mark.parametrize('kwargs', [{'max_delegations': 0}, {'max_delegations': True}, {'timeout_seconds': 0}, {'timeout_seconds': float('nan')}, {'timeout_seconds': True}])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        WorkflowConfig(**kwargs)


def test_terminal_transition():
    ctx = WorkflowContext()
    ctx.transition(S.FAILED)
    with pytest.raises(ValueError):
        ctx.transition(S.RUNNING)


@pytest.mark.asyncio
async def test_success():
    supervisor, worker = setup()
    requests = (AgentRequest('one'), AgentRequest('two'))
    result = await supervisor.run(requests, eligible_names=frozenset({'worker'}))
    assert result.is_success and result.output == 'done'
    assert result.delegation_count == 2 and worker.run.await_count == 2
    assert [e.status for e in result.events] == [S.PENDING, S.ROUTING, S.RUNNING, S.ROUTING, S.RUNNING, S.COMPLETED]
    assert len(result.messages) == 4
    for i, request in enumerate(requests):
        assert result.messages[2*i].correlation_id == result.messages[2*i+1].correlation_id == request.request_id
        assert result.messages[2*i].workflow_id == result.workflow_id


@pytest.mark.asyncio
@pytest.mark.parametrize('status', [AgentStatus.FAILED, AgentStatus.TIMEOUT])
async def test_fail_fast(status):
    supervisor, worker = setup(status)
    result = await supervisor.run((AgentRequest('one'), AgentRequest('two')), eligible_names=frozenset({'worker'}))
    assert result.status == S.FAILED and result.error_code == 'Failure'
    assert worker.run.await_count == 1 and result.output is None


@pytest.mark.asyncio
async def test_limit():
    supervisor, worker = setup(config=WorkflowConfig(max_delegations=1))
    result = await supervisor.run((AgentRequest('one'), AgentRequest('two')), eligible_names=frozenset({'worker'}))
    assert result.error_code == 'DelegationLimitExceeded' and result.delegation_count == 0
    worker.run.assert_not_awaited()


@pytest.mark.asyncio
async def test_timeout():
    supervisor, worker = setup(delay=1, config=WorkflowConfig(timeout_seconds=.02))
    result = await supervisor.run((AgentRequest('one'),), eligible_names=frozenset({'worker'}))
    assert result.status == S.TIMEOUT and result.delegation_count == 1


@pytest.mark.asyncio
async def test_cancel():
    supervisor, worker = setup(delay=1)
    task = asyncio.create_task(supervisor.run((AgentRequest('one'),), eligible_names=frozenset({'worker'})))
    await asyncio.sleep(.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_isolation():
    supervisor, _ = setup(delay=.01)
    a, b = await asyncio.gather(*(supervisor.run((AgentRequest(t),), eligible_names=frozenset({'worker'})) for t in ('a', 'b')))
    assert a.workflow_id != b.workflow_id
    assert a.results[0].request_id != b.results[0].request_id
    assert all(m.workflow_id == a.workflow_id for m in a.messages)
    assert all(m.workflow_id == b.workflow_id for m in b.messages)


@pytest.mark.asyncio
async def test_no_eligible():
    supervisor, worker = setup()
    result = await supervisor.run((AgentRequest('one'),), eligible_names=frozenset())
    assert result.status == S.FAILED and result.error_code == 'RoutingError'
    worker.run.assert_not_awaited()


@pytest.mark.asyncio
async def test_duplicate():
    supervisor, _ = setup()
    request = AgentRequest('one')
    with pytest.raises(ValueError):
        await supervisor.run((request, request), eligible_names=frozenset({'worker'}))
