import asyncio
from types import SimpleNamespace
import pytest
from personal_ai_assistant.multi_agent import (
    AgentPlan, PlannedTask, PlanningBudget, PlanValidator, AdaptiveWorkflowExecutor,
    ReflectionResult, ReflectionDecision, WorkflowExecutor, AgentResult, AgentStatus)

class Registry:
    def list_agents(self):
        return [SimpleNamespace(config=SimpleNamespace(name=n, role=SimpleNamespace(value='research'))) for n in ('worker','other')]

class Planner:
    async def plan(self, goal, context):
        return AgentPlan((PlannedTask('a','research',required_capabilities=('research',),preferred_agent='worker'), PlannedTask('b','fix' if context['feedback'] else 'fail',('a',))))

class Delegator:
    def __init__(self): self.calls=[]
    async def delegate(self, request, *, eligible_names):
        self.calls.append((request.task,eligible_names))
        failed=request.task=='fail'
        return None, AgentResult(request.request_id, sorted(eligible_names)[0], AgentStatus.FAILED if failed else AgentStatus.SUCCESS, 1, output=None if failed else request.task, error_code='Failure' if failed else None)

class Reflector:
    async def reflect(self, goal, results):
        return ReflectionResult(ReflectionDecision.COMPLETE if all(r.result and r.result.is_success for r in results) else ReflectionDecision.REPLAN,'fix failure')

@pytest.mark.asyncio
async def test_replan_preserves_success():
    d=Delegator(); e=AdaptiveWorkflowExecutor(Planner(),PlanValidator(Registry()),WorkflowExecutor(d),Reflector())
    r=await e.run('goal',eligible_names=frozenset({'worker','other'}))
    assert r.decision==ReflectionDecision.COMPLETE
    assert [c[0] for c in d.calls]==['research','fail','fix']
    assert d.calls[0][1]==frozenset({'worker'})
    assert r.attempted_tasks==3

@pytest.mark.asyncio
async def test_budget():
    d=Delegator(); e=AdaptiveWorkflowExecutor(Planner(),PlanValidator(Registry()),WorkflowExecutor(d),Reflector(),PlanningBudget(max_tasks=2))
    r=await e.run('goal',eligible_names=frozenset({'worker'}))
    assert r.decision==ReflectionDecision.STOP and len(d.calls)==2

@pytest.mark.asyncio
async def test_concurrent_state():
    d=Delegator(); e=AdaptiveWorkflowExecutor(Planner(),PlanValidator(Registry()),WorkflowExecutor(d),Reflector())
    a,b=await asyncio.gather(*(e.run('goal',eligible_names=frozenset({'worker'})) for _ in range(2)))
    assert a.attempted_tasks==b.attempted_tasks==3

@pytest.mark.parametrize('tasks',[(),(PlannedTask('a','a',('b',)),),(PlannedTask('a','a',('b',)),PlannedTask('b','b',('a',)))])
def test_invalid_graph(tasks):
    with pytest.raises(ValueError): AgentPlan(tasks)

def test_permissions_and_fallback():
    v=PlanValidator(Registry())
    assert v.candidates(PlannedTask('a','a',preferred_agent='other'),{'worker'})==frozenset({'worker'})
    with pytest.raises(ValueError): v.candidates(PlannedTask('a','a',required_capabilities=('security',)),{'worker'})

@pytest.mark.parametrize('kwargs',[{'max_tasks':0},{'max_replans':-1},{'max_execution_seconds':float('nan')}])
def test_invalid_budget(kwargs):
    with pytest.raises(ValueError): PlanningBudget(**kwargs)
