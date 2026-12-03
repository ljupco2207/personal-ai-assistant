"""Offline integration checks for Agent, memory orchestration and CLI."""
import asyncio
from copy import deepcopy
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from personal_ai_assistant.capstone.agent import Agent
from personal_ai_assistant.capstone.agent_response_truncated_error import AgentResponseTruncatedError
from personal_ai_assistant.capstone.conversation import Conversation
from personal_ai_assistant.capstone.tool_setup import build_tool_registry
from personal_ai_assistant.capstone.security_setup import build_permission_policy
from personal_ai_assistant.memory.memory_context import MemoryContext
from personal_ai_assistant.memory.memory_record import MemoryRecord
from personal_ai_assistant.memory.memory_type import MemoryType
from personal_ai_assistant.memory.memory_search_result import MemorySearchResult
from personal_ai_assistant.memory.memory_context_builder import MemoryContextBuilder
from personal_ai_assistant.memory.memory_manager import MemoryManager
from personal_ai_assistant.memory.sqlite_memory_store import SQLiteMemoryStore
from personal_ai_assistant.memory.memory_lifecycle_service import MemoryLifecycleService
from personal_ai_assistant.memory.token_aware_context_manager import ContextBudgetExceededError

QUERY = 'What is my favorite language?'


def record(user_id='local_user', content='Swift is my favorite language.'):
    return MemoryRecord(user_id=user_id, memory_type=MemoryType.SEMANTIC,
                        key='favorite_programming_language', content=content,
                        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
                        updated_at=datetime(2026, 1, 1, tzinfo=timezone.utc))


def context():
    return MemoryContextBuilder().build(results=[MemorySearchResult(
        memory=record(), similarity=0.9, recency=1.0, score=0.9)])


def text_response(text='Swift', stop_reason='end_turn'):
    return SimpleNamespace(stop_reason=stop_reason, content=[
        SimpleNamespace(type='text', text=text)])


def tool_response():
    return SimpleNamespace(stop_reason='tool_use', content=[SimpleNamespace(
        type='tool_use', id='tool_1', name='get_current_time', input={})])


def make_agent(manager=None, responses=None, **kwargs):
    client = MagicMock()
    client.messages.create = AsyncMock(side_effect=responses if responses is not None else [text_response()])
    agent = Agent(client=client, registry=build_tool_registry(),
                  permission_policy=build_permission_policy(), memory_manager=manager, **kwargs)
    return agent, client


@pytest.fixture
def manager():
    mock = MagicMock(spec=MemoryManager)
    mock.user_id = 'local_user'
    mock.retrieve_context = AsyncMock(return_value=context())
    mock.learn = AsyncMock(return_value=[])
    return mock


@pytest.mark.asyncio
async def test_memory_injected(manager):
    agent, client = make_agent(manager)
    assert await agent.run(QUERY) == 'Swift'
    manager.retrieve_context.assert_awaited_once_with(query=QUERY)
    request = client.messages.create.await_args.kwargs
    assert context().text in request['system']
    assert request['messages'] == [{'role': 'user', 'content': QUERY}]
    manager.learn.assert_not_awaited()


@pytest.mark.asyncio
async def test_memory_reused_across_tool_steps(manager):
    agent, client = make_agent(manager, [tool_response(), text_response()])
    await agent.run(QUERY)
    manager.retrieve_context.assert_awaited_once()
    assert client.messages.create.await_count == 2
    assert all(context().text in call.kwargs['system'] for call in client.messages.create.await_args_list)


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['absent', 'empty', 'error', 'timeout'])
async def test_optional_memory_fallback(manager, mode):
    if mode == 'absent':
        manager = None
    elif mode == 'empty':
        manager.retrieve_context.return_value = MemoryContext(text='')
    elif mode == 'error':
        manager.retrieve_context.side_effect = RuntimeError('offline')
    else:
        async def slow(**kwargs):
            await asyncio.Event().wait()
        manager.retrieve_context.side_effect = slow
    agent, client = make_agent(manager, memory_retrieval_timeout_seconds=0.01)
    assert await agent.run(QUERY) == 'Swift'
    assert client.messages.create.await_args.kwargs['system'] == agent.SYSTEM_PROMPT


@pytest.mark.asyncio
async def test_retrieval_cancellation_propagates(manager):
    manager.retrieve_context.side_effect = asyncio.CancelledError
    agent, client = make_agent(manager)
    with pytest.raises(asyncio.CancelledError):
        await agent.run(QUERY)
    client.messages.create.assert_not_awaited()


@pytest.mark.parametrize('timeout', [0, -1, True, float('inf'), float('nan'), '10'])
def test_invalid_memory_timeout(timeout):
    with pytest.raises(ValueError, match='memory_retrieval_timeout_seconds'):
        make_agent(memory_retrieval_timeout_seconds=timeout)


def selection(**kwargs):
    return SimpleNamespace(messages=deepcopy(kwargs['current_turn']), total_history_turns=0,
                           included_history_turns=0, excluded_history_turns=0,
                           estimated_input_tokens=100, remaining_input_tokens=1000, was_trimmed=False)


@pytest.mark.asyncio
@pytest.mark.parametrize('summary', [False, True])
async def test_context_budget_drops_memory(manager, summary):
    cm = MagicMock()
    cm.budget.reserved_output_tokens = 1024
    cm.context_manager.budget.reserved_output_tokens = 1024
    def select(**kwargs):
        if context().text in kwargs['system_prompt']:
            raise ContextBudgetExceededError('memory too large')
        result = selection(**kwargs)
        if summary:
            return SimpleNamespace(context=result, messages=result.messages,
                system_prompt=kwargs['system_prompt'], summary_used=False,
                summary_updated=False, summary=None, summary_error=None)
        return result
    cm.select = AsyncMock(side_effect=select) if summary else MagicMock(side_effect=select)
    key = 'summary_aware_context_manager' if summary else 'token_aware_context_manager'
    agent, client = make_agent(manager, **{key: cm})
    assert await agent.run(QUERY) == 'Swift'
    assert cm.select.call_count == 2
    assert client.messages.create.await_args.kwargs['system'] == agent.SYSTEM_PROMPT


@pytest.mark.asyncio
async def test_mandatory_context_overflow_propagates(manager):
    cm = MagicMock()
    cm.budget.reserved_output_tokens = 1024
    cm.select.side_effect = ContextBudgetExceededError('too large')
    agent, client = make_agent(manager, token_aware_context_manager=cm)
    conversation = Conversation()
    with pytest.raises(ContextBudgetExceededError):
        await agent.run(QUERY, conversation)
    assert cm.select.call_count == 2
    assert conversation.messages == []
    client.messages.create.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('after_tool', [False, True])
async def test_truncation_does_not_commit(manager, after_tool):
    responses = [text_response('partial', 'max_tokens')]
    if after_tool:
        responses.insert(0, tool_response())
    agent, client = make_agent(manager, responses)
    conversation = Conversation()
    conversation.messages = [{'role': 'user', 'content': 'old'}, {'role': 'assistant', 'content': 'answer'}]
    before = deepcopy(conversation.messages)
    with pytest.raises(AgentResponseTruncatedError):
        await agent.run(QUERY, conversation)
    assert conversation.messages == before
    manager.learn.assert_not_awaited()


@pytest.fixture
def real_manager(tmp_path):
    store = SQLiteMemoryStore(path=tmp_path / 'memory.db')
    retriever = MagicMock()
    retriever.retrieve.return_value = []
    extraction = MagicMock()
    extraction.extract_and_store = AsyncMock(return_value=[])
    return MemoryManager(user_id='local_user', store=store, retriever=retriever,
        context_builder=MemoryContextBuilder(), extraction_service=extraction,
        lifecycle_service=MemoryLifecycleService(store), retrieval_k=3)


@pytest.mark.asyncio
async def test_manager_retrieval_scope(real_manager):
    await real_manager.retrieve_context(QUERY, memory_type=MemoryType.SEMANTIC)
    real_manager.retriever.retrieve.assert_called_once_with(user_id='local_user', query=QUERY,
        k=3, memory_type=MemoryType.SEMANTIC)


@pytest.mark.asyncio
async def test_manager_learning_scope(real_manager):
    messages = [{'role': 'user', 'content': QUERY}]
    await real_manager.learn('conversation_1', messages)
    real_manager.extraction_service.extract_and_store.assert_awaited_once_with(
        user_id='local_user', conversation_id='conversation_1', messages=messages)


@pytest.mark.asyncio
async def test_manager_list_isolation(real_manager):
    own, other = record(), record('other_user')
    real_manager.store.upsert(own)
    real_manager.store.upsert(other)
    assert [m.memory_id for m in await real_manager.list_memories()] == [own.memory_id]


@pytest.mark.asyncio
@pytest.mark.parametrize('operation', ['delete_memory', 'deactivate_memory'])
async def test_manager_mutation_isolation(real_manager, operation):
    other = record('other_user')
    real_manager.store.upsert(other)
    result = await getattr(real_manager, operation)(other.memory_id)
    assert not result.changed
    assert real_manager.store.get('other_user', other.memory_id) == other


@pytest.mark.asyncio
async def test_manager_deactivate_and_delete(real_manager):
    own = record()
    real_manager.store.upsert(own)
    assert (await real_manager.deactivate_memory(own.memory_id)).changed
    assert await real_manager.list_memories() == []
    assert len(await real_manager.list_memories(active_only=False)) == 1
    assert (await real_manager.delete_memory(own.memory_id)).changed
    assert await real_manager.list_memories(active_only=False) == []


@pytest.mark.asyncio
@pytest.mark.parametrize('method,args', [('retrieve_context', (' ',)), ('learn', (' ', [])),
    ('delete_memory', (' ',)), ('deactivate_memory', (' ',))])
async def test_manager_rejects_blank_inputs(real_manager, method, args):
    with pytest.raises(ValueError):
        await getattr(real_manager, method)(*args)

# Import the example by path so tests do not depend on examples being a package.
@pytest.fixture
def cli():
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / 'examples' / 'personal_agent_cli.py'
    spec = importlib.util.spec_from_file_location('memory_cli_under_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.asyncio
@pytest.mark.parametrize('command,initial,expected', [('/memory off', True, False),
    ('/memory on', False, True), ('/memory invalid', True, True),
    ('/memory', False, False)])
async def test_cli_toggle(cli, manager, command, initial, expected):
    assert await cli.handle_memory_command(command, manager, initial) == (True, expected)
    manager.learn.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('command,active', [('/memories', True), ('/memories all', False)])
async def test_cli_list(cli, manager, command, active):
    manager.list_memories = AsyncMock(return_value=[])
    assert await cli.handle_memory_command(command, manager, True) == (True, True)
    assert manager.list_memories.await_count == 1
    assert manager.list_memories.await_args.kwargs.get('active_only', True) == active


@pytest.mark.asyncio
@pytest.mark.parametrize('command,method', [('/forget abc', 'delete_memory'),
    ('/deactivate abc', 'deactivate_memory')])
async def test_cli_mutation(cli, manager, command, method):
    action = AsyncMock(return_value=SimpleNamespace(changed=False, reason='not found'))
    setattr(manager, method, action)
    assert await cli.handle_memory_command(command, manager, True) == (True, True)
    action.assert_awaited_once()
    call = action.await_args
    assert call.args == ('abc',) or call.kwargs == {'memory_id': 'abc'}


@pytest.mark.asyncio
async def test_cli_unknown_command(cli, manager):
    assert await cli.handle_memory_command('/unknown', manager, True) == (False, True)


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['success', 'error', 'timeout'])
async def test_cli_learning_isolated(cli, manager, mode):
    if mode == 'error':
        manager.learn.side_effect = RuntimeError('offline')
    elif mode == 'timeout':
        async def slow(**kwargs):
            await asyncio.Event().wait()
        manager.learn.side_effect = slow
    await cli.learn_from_turn(manager, 'conversation_1', QUERY, timeout_seconds=0.01)
    manager.learn.assert_awaited_once_with(conversation_id='conversation_1',
        messages=[{'role': 'user', 'content': QUERY}])


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['success', 'save_error', 'disabled', 'agent_error', 'truncated'])
async def test_cli_turn_order(cli, manager, monkeypatch, mode):
    events = []
    agent = MagicMock()
    agent.memory_manager = manager
    conversation_manager = MagicMock()
    conversation_manager.user_id = 'local_user'
    conversation_manager.create_conversation.return_value = Conversation()
    # Accommodate the manager's create() naming used in earlier lessons.
    conversation_manager.create.return_value = conversation_manager.create_conversation.return_value
    async def run(**kwargs):
        events.append('run')
        if mode == 'agent_error':
            raise RuntimeError('offline')
        if mode == 'truncated':
            raise AgentResponseTruncatedError(1024)
        return 'Swift'
    def save(conversation):
        events.append('save')
        if mode == 'save_error':
            raise RuntimeError('disk unavailable')
    async def learn(**kwargs):
        events.append('learn')
        return []
    agent.run = AsyncMock(side_effect=run)
    conversation_manager.save.side_effect = save
    manager.learn.side_effect = learn
    inputs = iter([QUERY, '/exit'])
    monkeypatch.setattr('builtins.input', lambda *args: next(inputs))
    await cli.run_cli(agent, conversation_manager, manager, learning_enabled=mode != 'disabled')
    expected = {'success': ['run', 'save', 'learn'], 'save_error': ['run', 'save'],
                'disabled': ['run', 'save'], 'agent_error': ['run'], 'truncated': ['run']}
    assert events == expected[mode]


@pytest.mark.asyncio
@pytest.mark.parametrize('mismatch', ['manager', 'user'])
async def test_cli_rejects_mismatched_dependencies(cli, manager, mismatch):
    agent = MagicMock()
    agent.memory_manager = manager if mismatch == 'user' else None
    conversation_manager = MagicMock()
    conversation_manager.user_id = 'other_user' if mismatch == 'user' else 'local_user'
    with pytest.raises(ValueError):
        await cli.run_cli(agent, conversation_manager, manager)
