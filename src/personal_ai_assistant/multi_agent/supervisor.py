import asyncio
from time import perf_counter
from .agent_delegator import AgentDelegator
from .agent_request import AgentRequest
from .agent_message import AgentMessage
from .routing_decision import RoutingDecision
from .workflow_config import WorkflowConfig
from .workflow_context import WorkflowContext
from .workflow_result import WorkflowResult
from .workflow_status import WorkflowStatus as S

from personal_ai_assistant.integrations.langsmith.tracing import trace_operation

class Supervisor:
    """Run a trusted, predetermined sequence; no autonomous retries or planning."""
    def __init__(self, delegator: AgentDelegator, config: WorkflowConfig | None = None) -> None:
        self._delegator = delegator
        self._config = config or WorkflowConfig()

    @trace_operation("supervisor.run", run_type="chain")
    async def run(self, requests: tuple[AgentRequest, ...], *, eligible_names: frozenset[str]) -> WorkflowResult:
        if not requests or any(not isinstance(r, AgentRequest) for r in requests):
            raise ValueError('Expected nonempty requests')
        if len({r.request_id for r in requests}) != len(requests):
            raise ValueError('Duplicate request IDs')
        requests = tuple(requests)
        eligible_names = frozenset(eligible_names)
        ctx = WorkflowContext()
        started = perf_counter()
        error_code = None
        deadline = asyncio.timeout(self._config.timeout_seconds)
        try:
            async with deadline:
                if len(requests) > self._config.max_delegations:
                    raise ValueError('DelegationLimitExceeded')
                for request in requests:
                    ctx.transition(S.ROUTING, request.request_id)
                    ctx.delegation_count += 1
                    def on_routed(decision: RoutingDecision) -> None:
                        ctx.transition(S.RUNNING, request.request_id)
                        ctx.messages.append(AgentMessage.for_request(ctx.workflow_id, 'supervisor', decision.agent_name, request))
                    _, result = await self._delegator.delegate(request, eligible_names=eligible_names, on_routed=on_routed)
                    if deadline.expired():
                        raise TimeoutError()
                    ctx.results.append(result)
                    ctx.messages.append(AgentMessage.for_result(ctx.messages[-1], result))
                    if not result.is_success:
                        error_code = result.error_code
                        ctx.transition(S.FAILED, request.request_id)
                        break
                else:
                    ctx.transition(S.COMPLETED)
        except asyncio.CancelledError:
            ctx.transition(S.CANCELLED)
            raise
        except Exception as error:
            error_code = 'DelegationLimitExceeded' if str(error) == 'DelegationLimitExceeded' else type(error).__name__
            ctx.transition(S.TIMEOUT if deadline.expired() else S.FAILED)
        return WorkflowResult(ctx.workflow_id, ctx.status, tuple(ctx.results), tuple(ctx.events), tuple(ctx.messages), ctx.delegation_count, (perf_counter()-started)*1000, error_code)

    @trace_operation("supervisor.run_plan", run_type="chain", status_resolver=lambda result: result.status.value)
    async def run_plan(self, plan, *, eligible_names, strategy=None, max_concurrency=5, max_context_characters=16000, fail_fast=False):
        from .workflow_executor import WorkflowExecutor
        from .execution_strategy import ExecutionStrategy
        executor = WorkflowExecutor(self._delegator, self._config, max_concurrency=max_concurrency, max_context_characters=max_context_characters, fail_fast=fail_fast)
        return await executor.run(plan, eligible_names=eligible_names, strategy=ExecutionStrategy.PARALLEL if strategy is None else strategy)
