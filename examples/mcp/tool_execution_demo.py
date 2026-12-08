import asyncio
from personal_ai_assistant.integrations.mcp.client import connect
from personal_ai_assistant.integrations.mcp.server_config import ServerConfig

async def main():
    async with connect(ServerConfig()) as session:
        print(await session.call_tool("add_numbers", arguments={"a": 10, "b": 20}))

if __name__ == "__main__":
    asyncio.run(main())
