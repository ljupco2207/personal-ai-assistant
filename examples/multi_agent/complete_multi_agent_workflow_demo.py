"""Complete multi agent workflow: offline demonstration."""
import asyncio
from personal_ai_assistant.multi_agent import InMemoryTelemetryExporter, Tracer, BudgetManager, Usage, WorkflowPlan, WorkflowTask, WorkflowExecutor, ResultAggregator, WorkflowStatus, EvaluationRunner, ReferenceEvaluator, EvaluationDataset, EvaluationCase, QualityGate
from decimal import Decimal as D
from mock_agents import delegator, ELIGIBLE

async def main():
    exporter = InMemoryTelemetryExporter()
    tracer = Tracer(exporter)
    manager = BudgetManager(Usage(D('.10'),10000,10000,3))
    plan = WorkflowPlan((WorkflowTask('research','explain RAG'),WorkflowTask('code','implement API',('research',)),WorkflowTask('review','review code',('code',))))
    # Reserve a simulated upper bound before executing the three mock calls.
    key = await manager.reserve(Usage(D('.03'),3000,3000,3))
    with tracer.span('workflow'):
        result = await WorkflowExecutor(delegator()).run(plan,eligible_names=ELIGIBLE)
    # Mock calls are free; these figures demonstrate accounting only.
    await manager.reconcile(key,Usage(D('.015'),1500,1500,3))
    outputs = ResultAggregator.aggregate(result.tasks)
    async def execute(case): return outputs.get('review') if result.status == WorkflowStatus.COMPLETED else None
    report = await EvaluationRunner((ReferenceEvaluator(),)).run(EvaluationDataset((EvaluationCase('review','Check mock review','Review complete'),)),execute)
    gate = QualityGate().evaluate(report)
    assert gate.passed
    print('Mock workflow accepted:', gate.passed, 'Simulated cost:', manager.spent.cost)

if __name__ == "__main__":
    asyncio.run(main())
