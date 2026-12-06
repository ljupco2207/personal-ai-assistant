"""Recover from a failed mock task through reflection and replanning."""
import asyncio
from personal_ai_assistant.multi_agent import (
    AgentPlan, PlannedTask, ReflectionDecision, AdaptiveWorkflowExecutor,
    PlanValidator, WorkflowExecutor, AgentResult, AgentStatus,
)
from mock_agents import registry, ELIGIBLE
from mock_planning import Reflector

class Planner:
    async def plan(self, goal, context):
        return AgentPlan((PlannedTask('research','research',preferred_agent='research'),
            PlannedTask('code','repair' if context['feedback'] else 'fail',('research',),preferred_agent='coding')))

class MockDelegator:
    def __init__(self): self.calls = []
    async def delegate(self, request, *, eligible_names):
        self.calls.append(request.task)
        failed = request.task == 'fail'
        return None, AgentResult(request.request_id, sorted(eligible_names)[0],
            AgentStatus.FAILED if failed else AgentStatus.SUCCESS, 1,
            output=None if failed else request.task, error_code='MockFailure' if failed else None)

async def main():
    mock = MockDelegator()
    result = await AdaptiveWorkflowExecutor(Planner(),PlanValidator(registry()),WorkflowExecutor(mock),Reflector()).run('Build API',eligible_names=ELIGIBLE)
    assert result.decision == ReflectionDecision.COMPLETE
    assert mock.calls == ['research','fail','repair']
    print('Recovered through reflection:', mock.calls)

if __name__ == '__main__':
    asyncio.run(main())
