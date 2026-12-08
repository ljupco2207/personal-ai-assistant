import asyncio
from personal_ai_assistant.integrations.mcp.client import connect
from personal_ai_assistant.integrations.mcp.server_config import ServerConfig

async def main():
    async with connect(ServerConfig()) as session:
        print([t.name for t in (await session.list_tools()).tools])

if __name__ == "__main__":
    asyncio.run(main())
