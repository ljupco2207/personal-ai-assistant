import math
from dataclasses import dataclass
from .agent_status import AgentStatus

@dataclass(frozen=True)
class AgentResult:
    request_id: str
    agent_name: str
    status: AgentStatus
    duration_ms: float
    output: str | None = None
    error_code: str | None = None

    def __post_init__(self) -> None:
        for name in ("request_id", "agent_name"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be nonblank")
        if not isinstance(self.status, AgentStatus):
            raise ValueError("Invalid status")
        value = self.duration_ms
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError("Invalid duration")
        if self.status == AgentStatus.SUCCESS:
            if not isinstance(self.output, str) or self.error_code is not None:
                raise ValueError("Success requires string output and no error")
        elif self.output is not None or not isinstance(self.error_code, str) or not self.error_code.strip():
            raise ValueError("Failure requires an error code and no output")

    @property
    def is_success(self) -> bool:
        return self.status == AgentStatus.SUCCESS
