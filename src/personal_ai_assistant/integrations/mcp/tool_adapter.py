from dataclasses import dataclass
from typing import Any
from jsonschema import validate
from .exceptions import MCPToolError

@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    input_schema: dict[str, Any]

@dataclass(frozen=True)
class ToolResult:
    content: tuple[dict[str, Any], ...]
    structured_content: dict[str, Any] | None

class ToolAdapter:
    def __init__(self, namespace: str, session, allowed_tools: set[str]):
        self.namespace = namespace
        self.session = session
        self.allowed_tools = frozenset(allowed_tools)
        self._tools = {}

    async def discover(self) -> list[ToolDefinition]:
        tools = {}
        cursor = None
        seen = set()
        while True:
            page = await self.session.list_tools(cursor=cursor) if cursor else await self.session.list_tools()
            for tool in page.tools:
                name = f"{self.namespace}.{tool.name}"
                if name in self.allowed_tools:
                    tools[name] = ToolDefinition(name, tool.description or "", tool.inputSchema)
            cursor = page.nextCursor
            if not cursor:
                break
            if cursor in seen:
                raise MCPToolError("Repeated discovery cursor")
            seen.add(cursor)
        self._tools = tools
        return list(tools.values())

    async def execute(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        if name not in self.allowed_tools or name not in self._tools:
            raise PermissionError(f"Tool not authorized or discovered: {name}")
        validate(arguments, self._tools[name].input_schema)
        result = await self.session.call_tool(name[len(self.namespace)+1:], arguments=arguments)
        if result.isError:
            raise MCPToolError(f"Remote tool failed: {name}")
        return ToolResult(tuple(item.model_dump(mode="json") for item in result.content), getattr(result, "structuredContent", None))
