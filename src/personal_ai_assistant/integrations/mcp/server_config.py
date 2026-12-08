from dataclasses import dataclass
import re
import sys
from mcp import StdioServerParameters

@dataclass(frozen=True)
class ServerConfig:
    name: str = "local"
    command: str = sys.executable
    args: tuple[str, ...] = ("-m", "personal_ai_assistant.integrations.mcp.server")

    def __post_init__(self):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", self.name):
            raise ValueError("Invalid server namespace")

    def parameters(self) -> StdioServerParameters:
        return StdioServerParameters(command=self.command, args=list(self.args))
