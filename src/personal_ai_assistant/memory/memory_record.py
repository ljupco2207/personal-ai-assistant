from dataclasses import dataclass, field
from datetime import datetime, timezone
from uuid import uuid4

from personal_ai_assistant.memory.memory_type import MemoryType


@dataclass(frozen=True)
class MemoryRecord:
    user_id: str
    memory_type: MemoryType
    key: str
    content: str

    memory_id: str = field(
        default_factory=lambda: uuid4().hex
    )

    importance: float = 0.5
    confidence: float = 1.0

    created_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    updated_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    expires_at: datetime | None = None
    source_conversation_id: str | None = None
    is_active: bool = True

    def __post_init__(self) -> None:
        if not self.user_id.strip():
            raise ValueError("User ID must not be empty")

        if not self.key.strip():
            raise ValueError("Memory key must not be empty")

        if not self.content.strip():
            raise ValueError("Memory content must not be empty")

        if not 0.0 <= self.importance <= 1.0:
            raise ValueError(
                "Importance must be between 0 and 1"
            )

        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(
                "Confidence must be between 0 and 1"
            )

        for timestamp in (
            self.created_at,
            self.updated_at,
            self.expires_at,
        ):
            if timestamp is not None:
                if timestamp.utcoffset() is None:
                    raise ValueError(
                        "Timestamps must be timezone-aware"
                    )

        if self.updated_at < self.created_at:
            raise ValueError(
                "Updated time cannot precede creation time"
            )

    def is_expired(self, now: datetime | None = None) -> bool:
        if self.expires_at is None:
            return False

        current_time = (
            now if now is not None
            else datetime.now(timezone.utc)
        )

        if current_time.utcoffset() is None:
            raise ValueError("Current time must be timezone-aware")

        return current_time >= self.expires_at

    def is_available(self, now: datetime | None = None) -> bool:
        return self.is_active and not self.is_expired(now)