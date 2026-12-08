import asyncio
from personal_ai_assistant.integrations.mcp.client import connect
from personal_ai_assistant.integrations.mcp.server_config import ServerConfig
import pytest

def test_namespace_validation():
    with pytest.raises(ValueError):
        ServerConfig(name="bad.name")

def test_real_session():
    async def run():
        async with connect(ServerConfig()) as session:
            assert {t.name for t in (await session.list_tools()).tools} >= {"add_numbers", "analyze_text"}
            result = await session.call_tool("add_numbers", arguments={"a": 2, "b": 3})
            assert not result.isError
            assert any(c.text == "5" for c in result.content if c.type == "text")
            assert (await session.read_resource("project://description")).contents
            assert (await session.get_prompt("review_code", arguments={"code": "x=1"})).messages
    asyncio.run(run())
