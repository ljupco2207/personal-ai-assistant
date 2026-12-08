import asyncio
from personal_ai_assistant.integrations.mcp.client import connect
from personal_ai_assistant.integrations.mcp.server_config import ServerConfig

async def main():
    async with connect(ServerConfig()) as session:
        from personal_ai_assistant.integrations.mcp.tool_adapter import ToolAdapter
        adapter = ToolAdapter("local", session, {"local.add_numbers"})
        print(await adapter.discover())
        print(await adapter.execute("local.add_numbers", {"a": 10, "b": 20}))

if __name__ == "__main__":
    asyncio.run(main())
