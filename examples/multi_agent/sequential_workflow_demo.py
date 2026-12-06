"""Sequential workflow: offline demonstration."""
import asyncio
from personal_ai_assistant.multi_agent import WorkflowPlan, WorkflowTask, WorkflowExecutor, ExecutionStrategy, WorkflowStatus, ResultAggregator
from mock_agents import delegator, ELIGIBLE

async def main():
    plan = WorkflowPlan((WorkflowTask('research','explain RAG'), WorkflowTask('code','implement API',('research',)), WorkflowTask('review','review code',('research',))))
    result = await WorkflowExecutor(delegator(), max_concurrency=2).run(plan, eligible_names=ELIGIBLE, strategy=ExecutionStrategy.SEQUENTIAL)
    assert result.status == WorkflowStatus.COMPLETED
    print(result.status, ResultAggregator.aggregate(result.tasks))

if __name__ == "__main__":
    asyncio.run(main())
