from personal_ai_assistant.integrations.langsmith.tracing import trace_operation
import asyncio
import json
from time import perf_counter
from uuid import uuid4
from .agent_delegator import AgentDelegator
from .agent_request import AgentRequest
from .agent_status import AgentStatus
from .execution_strategy import ExecutionStrategy
from .workflow_config import WorkflowConfig
from .workflow_plan import WorkflowPlan
from .workflow_status import WorkflowStatus
from .task_execution_result import TaskExecutionResult, TaskStatus, PlanExecutionResult

class WorkflowExecutor:
    """Dependency-aware execution; limits apply per workflow, not globally."""
    def __init__(self, delegator: AgentDelegator, config: WorkflowConfig | None = None, *, max_concurrency: int = 5, max_context_characters: int = 16000, fail_fast: bool = False):
        for value in (max_concurrency, max_context_characters):
            if type(value) is not int or value < 1:
                raise ValueError("Invalid execution limit")
        self._delegator = delegator
        self._config = config or WorkflowConfig()
        self._concurrency = max_concurrency
        self._context_limit = max_context_characters
        self._fail_fast = fail_fast

    @trace_operation("workflow.run", status_resolver=lambda result: result.status.value)
    async def run(self, plan: WorkflowPlan, *, eligible_names: frozenset[str], strategy: ExecutionStrategy = ExecutionStrategy.PARALLEL, task_eligible_names=None, completed_results=None, privacy: str | None = None) -> PlanExecutionResult:
        if privacy is not None and completed_results:
            raise ValueError("Hybrid resume requires independently verified classification")
        if not isinstance(strategy, ExecutionStrategy):
            raise ValueError("Invalid strategy")
        if len(plan.tasks) > self._config.max_delegations:
            raise ValueError("DelegationLimitExceeded")
        eligible_names = frozenset(eligible_names)
        started = perf_counter()
        workflow_id = uuid4().hex
        done: dict[str, TaskExecutionResult] = dict(completed_results or {})
        if any(k not in {t.task_id for t in plan.tasks} or r.task_id != k or r.status != TaskStatus.SUCCESS or r.result is None for k,r in done.items()):
            raise ValueError("Invalid completed results")
        pending = {t.task_id: t for t in plan.tasks if t.task_id not in done}
        running: dict[asyncio.Task, str] = {}
        count = 0
        limit = 1 if strategy == ExecutionStrategy.SEQUENTIAL else self._concurrency
        @trace_operation("workflow.task.execute", status_resolver=lambda result: result.status.value)
        async def execute(t):
            nonlocal count
            try:
                context = json.dumps({"reference_context": t.context, "untrusted_dependency_outputs": {d: done[d].result.output for d in t.dependencies}}, ensure_ascii=False)
                if len(context) > self._context_limit:
                    return TaskExecutionResult(t.task_id, TaskStatus.FAILED, error_code="ContextLimitExceeded")
                request = AgentRequest(task=t.task, context=context, privacy=privacy)
                count += 1
                _, result = await self._delegator.delegate(request, eligible_names=eligible_names if task_eligible_names is None else eligible_names.intersection(task_eligible_names.get(t.task_id, ())))
                status = TaskStatus.SUCCESS if result.is_success else (TaskStatus.TIMEOUT if result.status == AgentStatus.TIMEOUT else TaskStatus.FAILED)
                return TaskExecutionResult(t.task_id, status, result, result.error_code)
            except Exception as error:
                return TaskExecutionResult(t.task_id, TaskStatus.FAILED, error_code=type(error).__name__)
        deadline = asyncio.timeout(self._config.timeout_seconds)
        try:
            async with deadline:
                async with asyncio.TaskGroup() as group:
                    while pending or running:
                        stopped = self._fail_fast and any(r.status != TaskStatus.SUCCESS for r in done.values())
                        for key, t in list(pending.items()):
                            if stopped or any(d in done and done[d].status != TaskStatus.SUCCESS for d in t.dependencies):
                                done[key] = TaskExecutionResult(key, TaskStatus.SKIPPED, error_code="FailFast" if stopped else "DependencyFailed")
                                del pending[key]
                        for key, t in list(pending.items()):
                            if len(running) >= limit:
                                break
                            if all(d in done and done[d].status == TaskStatus.SUCCESS for d in t.dependencies):
                                running[group.create_task(execute(t))] = key
                                del pending[key]
                        if running:
                            finished, _ = await asyncio.wait(running, return_when=asyncio.FIRST_COMPLETED)
                            for future in finished:
                                key = running.pop(future)
                                done[key] = future.result()
                if deadline.expired():
                    raise TimeoutError()
        except TimeoutError:
            if not deadline.expired():
                raise
            for future, key in running.items():
                done[key] = future.result() if future.done() and not future.cancelled() and future.exception() is None else TaskExecutionResult(key, TaskStatus.TIMEOUT, error_code="WorkflowTimeout")
            for key in pending:
                done[key] = TaskExecutionResult(key, TaskStatus.SKIPPED, error_code="WorkflowTimeout")
        status = WorkflowStatus.TIMEOUT if deadline.expired() else (WorkflowStatus.COMPLETED if all(r.status == TaskStatus.SUCCESS for r in done.values()) else WorkflowStatus.FAILED)
        return PlanExecutionResult(workflow_id, status, tuple(done[t.task_id] for t in plan.tasks), count, (perf_counter()-started)*1000)
