from contextlib import asynccontextmanager
from mcp import ClientSession
from mcp.client.stdio import stdio_client
from .server_config import ServerConfig

@asynccontextmanager
async def connect(config: ServerConfig):
    """Open and initialize a scoped MCP session."""
    async with stdio_client(config.parameters()) as (reader, writer):
        async with ClientSession(reader, writer) as session:
            await session.initialize()
            yield session
