import asyncio
import json
import pytest
from personal_ai_assistant.multi_agent import (WorkflowTask, WorkflowPlan, WorkflowExecutor, WorkflowConfig, ExecutionStrategy, TaskStatus, WorkflowStatus, AgentResult, AgentStatus, ResultAggregator, Supervisor)

class FakeDelegator:
    def __init__(self):
        self.active = self.peak = 0
        self.requests = []
    async def delegate(self, request, *, eligible_names):
        self.requests.append(request)
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            await asyncio.sleep(.01)
            failed = request.task == "fail"
            return None, AgentResult(request.request_id, "worker", AgentStatus.FAILED if failed else AgentStatus.SUCCESS, 10, output=None if failed else request.task, error_code="Failure" if failed else None)
        finally:
            self.active -= 1

@pytest.mark.parametrize("tasks", [(), (WorkflowTask("a","a"),WorkflowTask("a","b")), (WorkflowTask("a","a",("b",)),), (WorkflowTask("a","a",("b",)),WorkflowTask("b","b",("a",)))])
def test_invalid_graph(tasks):
    with pytest.raises(ValueError): WorkflowPlan(tasks)

@pytest.mark.asyncio
@pytest.mark.parametrize("strategy,peak", [(ExecutionStrategy.SEQUENTIAL,1),(ExecutionStrategy.PARALLEL,2)])
async def test_diamond(strategy,peak):
    d=FakeDelegator()
    plan=WorkflowPlan((WorkflowTask("review","review",("b","c")),WorkflowTask("a","research"),WorkflowTask("b","backend",("a",)),WorkflowTask("c","frontend",("a",))))
    r=await WorkflowExecutor(d,max_concurrency=2).run(plan,eligible_names=frozenset({"worker"}),strategy=strategy)
    assert r.status == WorkflowStatus.COMPLETED
    assert d.peak == peak
    assert json.loads(d.requests[-1].context)["untrusted_dependency_outputs"] == {"b":"backend","c":"frontend"}
    assert r.tasks[0].task_id == "review"
    assert ResultAggregator.aggregate(r.tasks)["a"] == "research"

@pytest.mark.asyncio
async def test_failure():
    d=FakeDelegator(); p=WorkflowPlan((WorkflowTask("a","fail"),WorkflowTask("b","b",("a",)),WorkflowTask("c","c",("b",)),WorkflowTask("d","d")))
    r=await WorkflowExecutor(d).run(p,eligible_names=frozenset({"worker"}))
    assert r.status == WorkflowStatus.FAILED
    assert [x.status for x in r.tasks] == [TaskStatus.FAILED,TaskStatus.SKIPPED,TaskStatus.SKIPPED,TaskStatus.SUCCESS]
    assert r.delegation_count == 2

@pytest.mark.asyncio
async def test_timeout():
    d=FakeDelegator(); p=WorkflowPlan((WorkflowTask("a","a"),WorkflowTask("b","b",("a",))))
    r=await WorkflowExecutor(d,WorkflowConfig(timeout_seconds=.001)).run(p,eligible_names=frozenset({"worker"}))
    assert r.status == WorkflowStatus.TIMEOUT and d.active == 0
    assert r.tasks[1].status == TaskStatus.SKIPPED

@pytest.mark.asyncio
async def test_cancel():
    d=FakeDelegator(); p=WorkflowPlan((WorkflowTask("a","a"),))
    task=asyncio.create_task(WorkflowExecutor(d).run(p,eligible_names=frozenset({"worker"})))
    await asyncio.sleep(.001); task.cancel()
    with pytest.raises(asyncio.CancelledError): await task
    assert d.active == 0

@pytest.mark.asyncio
async def test_context_limit():
    d=FakeDelegator(); p=WorkflowPlan((WorkflowTask("a","a",context="x"*100),))
    r=await WorkflowExecutor(d,max_context_characters=10).run(p,eligible_names=frozenset({"worker"}))
    assert r.tasks[0].error_code == "ContextLimitExceeded" and not d.requests

@pytest.mark.asyncio
async def test_budget():
    d=FakeDelegator(); p=WorkflowPlan((WorkflowTask("a","a"),WorkflowTask("b","b")))
    with pytest.raises(ValueError): await WorkflowExecutor(d,WorkflowConfig(max_delegations=1)).run(p,eligible_names=frozenset({"worker"}))
    assert not d.requests

@pytest.mark.asyncio
async def test_fail_fast():
    d=FakeDelegator(); p=WorkflowPlan((WorkflowTask("a","fail"),WorkflowTask("b","b")))
    r=await WorkflowExecutor(d,max_concurrency=1,fail_fast=True).run(p,eligible_names=frozenset({"worker"}))
    assert r.tasks[1].status == TaskStatus.SKIPPED

@pytest.mark.asyncio
async def test_supervisor():
    r=await Supervisor(FakeDelegator()).run_plan(WorkflowPlan((WorkflowTask("a","a"),)),eligible_names=frozenset({"worker"}))
    assert r.status == WorkflowStatus.COMPLETED
