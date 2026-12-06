import asyncio
from .agent_config import AgentConfig
from .agent_request import AgentRequest
from .agent_router import AgentRouter, RoutingError
from .routing_decision import RoutingDecision


class HybridAgentRouter:
    def __init__(self, rule_router: AgentRouter, llm_router: AgentRouter,
                 fallback_name: str | None = None) -> None:
        self._routers = (rule_router, llm_router)
        self._fallback = fallback_name

    async def route(self, request: AgentRequest,
                    candidates: tuple[AgentConfig, ...]) -> RoutingDecision:
        eligible = {c.name for c in candidates}
        for router in self._routers:
            if not eligible:
                break
            try:
                decision = await router.route(request, candidates)
                if isinstance(decision, RoutingDecision) and decision.agent_name in eligible:
                    return decision
            except asyncio.CancelledError:
                raise
            except Exception:
                # Classification failure only; never retry an executed task here.
                continue
        if self._fallback is not None and self._fallback in eligible:
            return RoutingDecision(self._fallback, 'fallback', 'No valid routing match')
        raise RoutingError('No eligible routing decision')
