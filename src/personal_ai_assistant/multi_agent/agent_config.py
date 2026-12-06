import math
import re
from dataclasses import dataclass
from .agent_role import AgentRole

@dataclass(frozen=True)
class AgentConfig:
    name: str
    role: AgentRole
    model: str
    system_prompt: str
    max_steps: int = 5
    max_output_tokens: int = 1024
    timeout_seconds: float = 120.0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", self.name):
            raise ValueError("Invalid agent name")
        if not isinstance(self.role, AgentRole):
            raise ValueError("Invalid agent role")
        for name in ("model", "system_prompt"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be nonblank")
        for name in ("max_steps", "max_output_tokens"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        value = self.timeout_seconds
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError("timeout_seconds must be positive and finite")
