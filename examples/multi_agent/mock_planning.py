from personal_ai_assistant.multi_agent import AgentPlan, PlannedTask, ReflectionResult, ReflectionDecision, AdaptiveWorkflowExecutor, PlanValidator, WorkflowExecutor
from mock_agents import registry, delegator, ELIGIBLE

class Planner:
    async def plan(self, goal, context):
        return AgentPlan((PlannedTask('research','explain RAG',preferred_agent='research'), PlannedTask('code','implement API',('research',),preferred_agent='coding')))

class Reflector:
    async def reflect(self, goal, results):
        ok = all(r.result and r.result.is_success for r in results)
        return ReflectionResult(ReflectionDecision.COMPLETE if ok else ReflectionDecision.REPLAN, 'Review execution results')

async def run():
    return await AdaptiveWorkflowExecutor(Planner(),PlanValidator(registry()),WorkflowExecutor(delegator()),Reflector()).run('Build an API',eligible_names=ELIGIBLE)
