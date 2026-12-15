import asyncio
from contextvars import ContextVar
import sys
from types import SimpleNamespace

import pytest

from personal_ai_assistant.multi_agent import (
    AgentConfig, AgentRole, AgentRegistry, SpecializedAgent, AgentDelegator,
    RuleBasedRouter, WorkflowExecutor, WorkflowTask, WorkflowPlan,
    ExecutionStrategy, WorkflowConfig, WorkflowStatus,
)


@pytest.fixture
def traces(monkeypatch):
    records = []
    parent = ContextVar('trace_parent', default=None)
    monkeypatch.setenv('ASSISTANT_LANGSMITH_TRACING', 'true')
    monkeypatch.setenv('LANGSMITH_TRACING', 'true')
    monkeypatch.setenv('LANGSMITH_API_KEY', 'fake')
    def traceable(**options):
        def decorate(fn):
            async def invoke(*args, **kwargs):
                assert not args and not kwargs
                index = len(records)
                record = dict(name=options['name'], parent=parent.get(), output=None)
                records.append(record)
                token = parent.set(index)
                try:
                    record['output'] = await fn()
                    return record['output']
                finally:
                    parent.reset(token)
            return invoke
        return decorate
    monkeypatch.setitem(sys.modules, 'langsmith', SimpleNamespace(traceable=traceable))
    return records


class Engine:
    def __init__(self, fail=False):
        self.active = self.peak = 0
        self.fail = fail
    async def run(self, user_message, conversation=None):
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            await asyncio.sleep(.02)
            if self.fail:
                raise ValueError('private-error')
            return 'private-output'
        finally:
            self.active -= 1


def setup(engine, **kwargs):
    registry = AgentRegistry()
    registry.register(SpecializedAgent(engine, AgentConfig('research', AgentRole.RESEARCH, 'offline', 'research')))
    executor = WorkflowExecutor(AgentDelegator(registry, RuleBasedRouter()), **kwargs)
    plan = WorkflowPlan((
        WorkflowTask('a', 'research private-input'),
        WorkflowTask('b', 'explain private-input', ('a',)),
        WorkflowTask('c', 'investigate private-input', ('a',)),
    ))
    return executor, plan


@pytest.mark.asyncio
@pytest.mark.parametrize('strategy,peak', [(ExecutionStrategy.SEQUENTIAL,1),(ExecutionStrategy.PARALLEL,2)])
async def test_hierarchy(traces, strategy, peak):
    engine = Engine()
    executor, plan = setup(engine, max_concurrency=2)
    result = await executor.run(plan, eligible_names=frozenset({'research'}), strategy=strategy)
    assert result.status == WorkflowStatus.COMPLETED
    assert engine.peak == peak
    assert traces[0] == dict(name='workflow.run', parent=None, output={'status':'completed'})
    tasks = [i for i,r in enumerate(traces) if r['name']=='workflow.task.execute']
    assert len(tasks)==3
    for i in tasks:
        assert traces[i]['parent']==0
        children = [j for j,r in enumerate(traces) if r['parent']==i]
        assert len(children)==1 and traces[children[0]]['name']=='agent.delegate'
        assert any(r['parent']==children[0] and r['name']=='specialized_agent.run' for r in traces)
    assert 'private' not in repr(traces)


@pytest.mark.asyncio
async def test_failure(traces):
    executor, plan = setup(Engine(fail=True))
    result = await executor.run(plan, eligible_names=frozenset({'research'}))
    assert result.status == WorkflowStatus.FAILED
    assert traces[0]['output']=={'status':'failed'}
    assert [r['output'] for r in traces if r['name']=='workflow.task.execute']==[{'status':'failed'}]
    assert 'private' not in repr(traces)


@pytest.mark.asyncio
async def test_timeout(traces):
    engine = Engine()
    executor, plan = setup(engine, config=WorkflowConfig(timeout_seconds=.005))
    result = await executor.run(plan, eligible_names=frozenset({'research'}))
    assert result.status == WorkflowStatus.TIMEOUT
    assert traces[0]['output']=={'status':'timeout'}
    assert engine.active == 0


@pytest.mark.asyncio
async def test_cancel(traces):
    engine = Engine()
    executor, plan = setup(engine)
    task = asyncio.create_task(executor.run(plan, eligible_names=frozenset({'research'})))
    await asyncio.sleep(.005)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert traces[0]['output']=={'status':'raised'}
    assert engine.active == 0
