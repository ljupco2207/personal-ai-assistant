import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock
import pytest
from jsonschema import ValidationError
from personal_ai_assistant.integrations.mcp.tool_adapter import ToolAdapter
from personal_ai_assistant.integrations.mcp.exceptions import MCPToolError

def setup():
    session = NS(list_tools=AsyncMock(return_value=NS(tools=[NS(name="add", description="Add", inputSchema={"type":"object", "properties":{"a":{"type":"integer"}}, "required":["a"]})], nextCursor=None)), call_tool=AsyncMock(return_value=NS(isError=False, content=[], structuredContent={"result": 2})))
    return session, ToolAdapter("local", session, {"local.add"})

def test_discovery_and_execution():
    async def run():
        session, adapter = setup()
        assert [t.name for t in await adapter.discover()] == ["local.add"]
        assert (await adapter.execute("local.add", {"a": 2})).structured_content == {"result": 2}
        session.call_tool.assert_awaited_once_with("add", arguments={"a": 2})
    asyncio.run(run())

def test_denied():
    async def run():
        session, adapter = setup()
        await adapter.discover()
        with pytest.raises(PermissionError):
            await adapter.execute("other.add", {"a": 2})
        session.call_tool.assert_not_awaited()
    asyncio.run(run())

def test_invalid_arguments():
    async def run():
        session, adapter = setup()
        await adapter.discover()
        with pytest.raises(ValidationError):
            await adapter.execute("local.add", {"a": "bad"})
        session.call_tool.assert_not_awaited()
    asyncio.run(run())

def test_remote_error():
    async def run():
        session, adapter = setup()
        session.call_tool.return_value = NS(isError=True)
        await adapter.discover()
        with pytest.raises(MCPToolError):
            await adapter.execute("local.add", {"a": 2})
    asyncio.run(run())
