from dataclasses import dataclass, field
from uuid import uuid4

@dataclass(frozen=True)
class AgentRequest:
    task: str
    context: str = ""
    request_id: str = field(default_factory=lambda: uuid4().hex)

    def __post_init__(self) -> None:
        for name in ("task", "request_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be nonblank")
        if not isinstance(self.context, str):
            raise ValueError("context must be a string")
