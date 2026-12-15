"""Repeated offline mock workflows using the shared benchmark report."""
import asyncio
import json
from time import perf_counter
from personal_ai_assistant.benchmarking.benchmark_metrics import RequestMetrics
from personal_ai_assistant.benchmarking.benchmark_runner import BenchmarkRunner
from personal_ai_assistant.multi_agent import WorkflowPlan, WorkflowTask, WorkflowExecutor, ExecutionStrategy, WorkflowStatus
from mock_agents import delegator, ELIGIBLE


class WorkflowBenchmarkClient:
    def __init__(self, strategy):
        self.strategy = strategy

    async def measure(self, prompt):
        plan = WorkflowPlan((WorkflowTask('research', prompt), WorkflowTask('code', 'implement API', ('research',)), WorkflowTask('review', 'review code', ('research',))))
        start = perf_counter()
        result = await WorkflowExecutor(delegator(), max_concurrency=2).run(plan, eligible_names=ELIGIBLE, strategy=self.strategy)
        return RequestMetrics(perf_counter()-start, error=None if result.status == WorkflowStatus.COMPLETED else result.status.value)


async def main():
    for strategy in (ExecutionStrategy.SEQUENTIAL, ExecutionStrategy.PARALLEL):
        report = await BenchmarkRunner(WorkflowBenchmarkClient(strategy)).run(strategy.value, 'explain RAG', repetitions=20)
        print(json.dumps(report.summary(), indent=2))


if __name__ == '__main__':
    asyncio.run(main())
