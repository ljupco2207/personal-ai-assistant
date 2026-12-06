from .agent_protocol import AgentProtocol
from .agent_role import AgentRole

class AgentRegistry:
    def __init__(self) -> None:
        self._agents: dict[str, AgentProtocol] = {}

    def register(self, agent: AgentProtocol) -> None:
        name = agent.config.name
        if name in self._agents:
            raise ValueError(f"Agent already registered: {name}")
        self._agents[name] = agent

    def get(self, name: str) -> AgentProtocol:
        return self._agents[name]

    def list_agents(self) -> tuple[AgentProtocol, ...]:
        return tuple(self._agents.values())

    def find_by_role(self, role: AgentRole) -> tuple[AgentProtocol, ...]:
        return tuple(agent for agent in self._agents.values() if agent.config.role == role)
