from typing import Protocol
from .agent_config import AgentConfig
from .agent_request import AgentRequest
from .routing_decision import RoutingDecision


class RoutingError(RuntimeError):
    pass


class AgentRouter(Protocol):
    async def route(self, request: AgentRequest,
                    candidates: tuple[AgentConfig, ...]) -> RoutingDecision | None: ...
