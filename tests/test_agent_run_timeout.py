import asyncio
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from personal_ai_assistant.capstone.agent import Agent, AgentTimeoutError
from personal_ai_assistant.capstone.conversation import Conversation
from personal_ai_assistant.capstone.tool_registry import ToolRegistry


def make_agent(run_timeout_seconds=5.0):
    client = Mock()
    client.messages.create = AsyncMock()
    agent = Agent(client=client, registry=ToolRegistry(),
                  run_timeout_seconds=run_timeout_seconds)
    return agent, client


@pytest.mark.asyncio
async def test_agent_completes_before_deadline():
    agent, client = make_agent()
    client.messages.create.return_value = SimpleNamespace(
        stop_reason='end_turn',
        content=[SimpleNamespace(type='text', text='Completed successfully')],
    )
    assert await agent.run('Hello') == 'Completed successfully'
    client.messages.create.assert_awaited_once()


async def never_finish(**kwargs):
    await asyncio.Event().wait()


@pytest.mark.asyncio
async def test_agent_run_timeout():
    agent, client = make_agent(0.05)
    client.messages.create.side_effect = never_finish
    with pytest.raises(AgentTimeoutError):
        await asyncio.wait_for(agent.run('Hello'), timeout=5.0)


@pytest.mark.asyncio
async def test_agent_timeout_preserves_history():
    agent, client = make_agent(0.05)
    client.messages.create.side_effect = never_finish
    conversation = Conversation()
    conversation.messages = [
        {'role': 'user', 'content': 'Previous question'},
        {'role': 'assistant', 'content': 'Previous answer'},
    ]
    original_history = deepcopy(conversation.messages)
    with pytest.raises(AgentTimeoutError):
        await asyncio.wait_for(agent.run('New question', conversation), timeout=5.0)
    assert conversation.messages == original_history


@pytest.mark.asyncio
async def test_internal_timeout_is_not_agent_timeout():
    agent, client = make_agent()
    client.messages.create.side_effect = TimeoutError('Internal service timeout')
    with pytest.raises(TimeoutError) as error:
        await agent.run('Hello')
    assert not isinstance(error.value, AgentTimeoutError)


@pytest.mark.asyncio
async def test_agent_timeout_preserves_cause():
    agent, client = make_agent(0.05)
    client.messages.create.side_effect = never_finish
    with pytest.raises(AgentTimeoutError) as error:
        await asyncio.wait_for(agent.run('Hello'), timeout=5.0)
    assert isinstance(error.value.__cause__, TimeoutError)


@pytest.mark.parametrize('timeout', [0, -1, float('inf'), float('-inf'), float('nan'), True, False, None, '120'])
def test_invalid_run_timeout(timeout):
    with pytest.raises(ValueError, match='run_timeout_seconds must be'):
        make_agent(timeout)
