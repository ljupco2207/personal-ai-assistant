import asyncio
import math
from .agent_message import AgentMessage


class InMemoryMessageTransport:
    """Single-event-loop FIFO mailboxes; bounded capacity per registered recipient."""
    def __init__(self, recipients: tuple[str, ...], capacity: int = 100):
        if type(capacity) is not int or capacity < 1:
            raise ValueError('Capacity must be positive')
        if any(not isinstance(r, str) or not r.strip() for r in recipients):
            raise ValueError('Invalid recipient')
        if len(set(recipients)) != len(recipients):
            raise ValueError('Duplicate recipient')
        self._queues = {r: asyncio.Queue(maxsize=capacity) for r in recipients}

    def _queue(self, recipient: str):
        if recipient not in self._queues:
            raise ValueError('Unknown recipient')
        return self._queues[recipient]

    async def send(self, message: AgentMessage) -> None:
        if not isinstance(message, AgentMessage):
            raise TypeError('Expected AgentMessage')
        self._queue(message.sender)
        self._queue(message.recipient).put_nowait(message)

    async def receive(self, recipient: str, timeout_seconds: float | None = None) -> AgentMessage:
        if timeout_seconds is not None and (isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)) or not math.isfinite(timeout_seconds) or timeout_seconds <= 0):
            raise ValueError('Timeout must be positive and finite')
        queue = self._queue(recipient)
        async with asyncio.timeout(timeout_seconds):
            return await queue.get()
