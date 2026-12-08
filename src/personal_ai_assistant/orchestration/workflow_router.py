"""Explicit trusted engine selection, with no implicit fallback or retries."""
from typing import Protocol
from dataclasses import dataclass
from typing import Any

@dataclass(frozen=True)
class ToolRequest:
    name: str
    arguments: dict[str, Any]

class OrchestrationEngine(Protocol):
    async def run(self, request: ToolRequest) -> Any: ...

class WorkflowRouter:
    def __init__(self, engines: dict[str, OrchestrationEngine]):
        self._engines = dict(engines)

    async def run(self, engine: str, request: ToolRequest) -> Any:
        return await self._engines[engine].run(request)
