from personal_ai_assistant.integrations.langsmith.tracing import trace_operation
import asyncio
from collections.abc import Callable
from time import perf_counter
from .agent_registry import AgentRegistry
from .agent_request import AgentRequest
from .agent_result import AgentResult
from .agent_router import AgentRouter, RoutingError
from .agent_status import AgentStatus
from .routing_decision import RoutingDecision


class AgentDelegator:
    def __init__(self, registry: AgentRegistry, router: AgentRouter) -> None:
        self._registry = registry
        self._router = router

    @trace_operation("agent.delegate", status_resolver=lambda result: result[1].status.value)
    async def delegate(self, request: AgentRequest, *,
                       eligible_names: frozenset[str],
                       on_routed: Callable[[RoutingDecision], None] | None = None) -> tuple[RoutingDecision, AgentResult]:
        # Eligibility is supplied by trusted application code, never by the LLM.
        agents = {a.config.name: a for a in self._registry.list_agents()
                  if a.config.name in eligible_names}
        if not agents:
            raise RoutingError('No eligible agents')
        decision = await self._router.route(request, tuple(a.config for a in agents.values()))
        if not isinstance(decision, RoutingDecision) or decision.agent_name not in agents:
            raise RoutingError('Invalid delegation target')
        agent = agents[decision.agent_name]
        if on_routed is not None:
            on_routed(decision)
        started = perf_counter()
        deadline = asyncio.timeout(agent.config.timeout_seconds)
        try:
            async with deadline:
                result = await agent.run(request)
            if deadline.expired():
                raise TimeoutError()
            if not isinstance(result, AgentResult) or result.request_id != request.request_id or result.agent_name != decision.agent_name:
                raise ValueError('Mismatched agent result')
        except asyncio.CancelledError:
            raise
        except Exception as error:
            result = AgentResult(request.request_id, decision.agent_name,
                                 AgentStatus.TIMEOUT if deadline.expired() else AgentStatus.FAILED,
                                 (perf_counter()-started)*1000, error_code=type(error).__name__)
        return decision, result
