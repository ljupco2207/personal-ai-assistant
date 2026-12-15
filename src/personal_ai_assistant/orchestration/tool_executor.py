"""Shared, deny-by-default execution for explicitly registered capabilities."""
import asyncio
import math
from copy import deepcopy
from typing import Any, Protocol
from personal_ai_assistant.capstone.tool_permissions import ToolPermissionPolicy

class Backend(Protocol):
    async def execute(self, name: str, arguments: dict[str, Any]) -> Any: ...

from personal_ai_assistant.integrations.langsmith.tracing import trace_operation

class SharedToolExecutor:
    def __init__(self, policy: ToolPermissionPolicy, timeout_seconds: float = 30):
        if isinstance(timeout_seconds, bool) or not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError('Invalid timeout')
        self._policy = policy
        self._timeout = timeout_seconds
        self._backends: dict[str, Backend] = {}

    def register(self, name: str, backend: Backend) -> None:
        if not name or name in self._backends:
            raise ValueError('Invalid or duplicate tool name')
        self._backends[name] = backend

    @trace_operation("shared_tool.execute", run_type="tool")
    async def execute(self, name: str, arguments: dict[str, Any]) -> Any:
        if not self._policy.is_allowed(name):
            raise PermissionError(name)
        if name not in self._backends:
            raise KeyError(name)
        if not isinstance(arguments, dict):
            raise TypeError('Expected argument dictionary')
        async with asyncio.timeout(self._timeout) as deadline:
            result = await self._backends[name].execute(name, deepcopy(arguments))
        if deadline.expired():
            raise TimeoutError(name)
        return result
