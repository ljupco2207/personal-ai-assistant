from dataclasses import dataclass, field
from uuid import uuid4

@dataclass(frozen=True)
class AgentRequest:
    task: str
    context: str = ""
    request_id: str = field(default_factory=lambda: uuid4().hex)

    privacy: str | None = None

    def __post_init__(self) -> None:
        if self.privacy not in (None, "unknown", "private", "internal", "public"):
            raise ValueError("Invalid privacy")
        for name in ("task", "request_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be nonblank")
        if not isinstance(self.context, str):
            raise ValueError("context must be a string")
