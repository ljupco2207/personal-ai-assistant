from typing import Protocol
from .agent_message import AgentMessage


class MessageTransport(Protocol):
    async def send(self, message: AgentMessage) -> None: ...
    async def receive(self, recipient: str, timeout_seconds: float | None = None) -> AgentMessage: ...
