import asyncio
from personal_ai_assistant.integrations.mcp.client import connect
from personal_ai_assistant.integrations.mcp.server_config import ServerConfig

async def main():
    async with connect(ServerConfig()) as session:
        print(await session.list_resources())
        print(await session.read_resource("project://description"))
        print(await session.list_prompts())
        print(await session.get_prompt("review_code", arguments={"code": "x = 1"}))

if __name__ == "__main__":
    asyncio.run(main())
