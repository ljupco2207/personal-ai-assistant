from typing import Protocol
from .agent_config import AgentConfig
from .agent_request import AgentRequest
from .agent_result import AgentResult

class AgentProtocol(Protocol):
    @property
    def config(self) -> AgentConfig: ...

    async def run(self, request: AgentRequest) -> AgentResult: ...
