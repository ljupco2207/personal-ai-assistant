import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock
import pytest
from personal_ai_assistant.multi_agent import (
    AgentConfig, AgentRole, AgentRequest, AgentResult, AgentStatus, AgentRegistry,
    RoutingDecision, RoutingError, RuleBasedRouter, LLMAgentRouter,
    HybridAgentRouter, AgentDelegator,
)


def config(role):
    return AgentConfig(role.value + '_agent', role, 'model', 'prompt')


CANDIDATES = tuple(config(role) for role in AgentRole)


@pytest.mark.asyncio
@pytest.mark.parametrize('task,role', [('review code', 'review'), ('implement API', 'coding'),
    ('explain RAG', 'research'), ('remind me tomorrow', 'task'), ('hello!', 'general')])
async def test_rules(task, role):
    result = await RuleBasedRouter().route(AgentRequest(task), CANDIDATES)
    assert result.agent_name == role + '_agent'


@pytest.mark.asyncio
@pytest.mark.parametrize('task', ['something unclear', 'research and implement'])
async def test_ambiguous(task):
    assert await RuleBasedRouter().route(AgentRequest(task), CANDIDATES) is None


@pytest.mark.asyncio
async def test_ineligible_rule():
    assert await RuleBasedRouter().route(AgentRequest('implement API'), (config(AgentRole.GENERAL),)) is None


def mock_router(result=None, error=None):
    return SimpleNamespace(route=AsyncMock(return_value=result, side_effect=error))


@pytest.mark.asyncio
async def test_hybrid_short_circuit():
    llm = mock_router()
    result = await HybridAgentRouter(RuleBasedRouter(), llm).route(AgentRequest('hello'), CANDIDATES)
    assert result.strategy == 'rule'
    llm.route.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('invalid', [None, RoutingDecision('unknown', 'llm', 'reason')])
async def test_fallback(invalid):
    result = await HybridAgentRouter(mock_router(), mock_router(invalid), 'general_agent').route(AgentRequest('x'), CANDIDATES)
    assert result.strategy == 'fallback'


@pytest.mark.asyncio
async def test_fallback_ineligible():
    with pytest.raises(RoutingError):
        await HybridAgentRouter(mock_router(), mock_router(), 'general_agent').route(AgentRequest('x'), ())


@pytest.mark.asyncio
async def test_cancel_routing():
    with pytest.raises(asyncio.CancelledError):
        await HybridAgentRouter(mock_router(error=asyncio.CancelledError()), mock_router()).route(AgentRequest('x'), CANDIDATES)


@pytest.mark.asyncio
@pytest.mark.parametrize('raw,expected', [('{"agent_name":"coding_agent"}', 'coding_agent'), ('{"agent_name":null}', None)])
async def test_llm_valid(raw, expected):
    client = SimpleNamespace(messages=SimpleNamespace(create=AsyncMock(return_value=SimpleNamespace(stop_reason='end_turn', content=[SimpleNamespace(type='text', text=raw)]))))
    result = await LLMAgentRouter(client).route(AgentRequest('x'), CANDIDATES)
    assert (result.agent_name if result else None) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize('raw', ['bad json', '{"agent_name":"unknown"}', '{"agent_name":1}', '[]', '{"agent_name":"coding_agent","extra":1}'])
async def test_llm_invalid(raw):
    client = SimpleNamespace(messages=SimpleNamespace(create=AsyncMock(return_value=SimpleNamespace(stop_reason='end_turn', content=[SimpleNamespace(type='text', text=raw)]))))
    with pytest.raises(RoutingError):
        await LLMAgentRouter(client).route(AgentRequest('x'), CANDIDATES)


def setup_delegator(request, result=None, error=None, target='coding_agent'):
    agent = SimpleNamespace(config=config(AgentRole.CODING), run=AsyncMock(return_value=result, side_effect=error))
    registry = AgentRegistry()
    registry.register(agent)
    return AgentDelegator(registry, mock_router(RoutingDecision(target, 'rule', 'test'))), agent


@pytest.mark.asyncio
async def test_delegate_success():
    request = AgentRequest('implement API')
    result = AgentResult(request.request_id, 'coding_agent', AgentStatus.SUCCESS, 1, output='done')
    delegator, agent = setup_delegator(request, result)
    decision, actual = await delegator.delegate(request, eligible_names=frozenset({'coding_agent'}))
    assert actual == result and decision.agent_name == 'coding_agent'
    agent.run.assert_awaited_once_with(request)


@pytest.mark.asyncio
@pytest.mark.parametrize('target,eligible', [('unknown', {'coding_agent'}), ('coding_agent', set())])
async def test_reject_delegation(target, eligible):
    request = AgentRequest('x')
    delegator, agent = setup_delegator(request, target=target)
    with pytest.raises(RoutingError):
        await delegator.delegate(request, eligible_names=frozenset(eligible))
    agent.run.assert_not_awaited()


@pytest.mark.asyncio
async def test_failure_no_retry():
    request = AgentRequest('x')
    delegator, agent = setup_delegator(request, error=PermissionError('private detail'))
    _, result = await delegator.delegate(request, eligible_names=frozenset({'coding_agent'}))
    assert result.status == AgentStatus.FAILED and result.error_code == 'PermissionError'
    agent.run.assert_awaited_once()


@pytest.mark.asyncio
async def test_mismatched_result():
    request = AgentRequest('x')
    delegator, _ = setup_delegator(request, AgentResult('other', 'coding_agent', AgentStatus.SUCCESS, 1, output='done'))
    _, result = await delegator.delegate(request, eligible_names=frozenset({'coding_agent'}))
    assert result.status == AgentStatus.FAILED


@pytest.mark.asyncio
async def test_cancel_delegation():
    request = AgentRequest('x')
    delegator, _ = setup_delegator(request, error=asyncio.CancelledError())
    with pytest.raises(asyncio.CancelledError):
        await delegator.delegate(request, eligible_names=frozenset({'coding_agent'}))
