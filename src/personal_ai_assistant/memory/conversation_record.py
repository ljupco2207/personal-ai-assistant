from dataclasses import dataclass, field
from datetime import datetime, timezone
from uuid import uuid4


@dataclass(frozen=True)
class ConversationRecord:
    user_id: str

    conversation_id: str = field(
        default_factory=lambda: uuid4().hex
    )

    title: str = "New conversation"

    created_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    updated_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    def __post_init__(self) -> None:
        if not self.user_id.strip():
            raise ValueError("User ID must not be empty")

        if not self.conversation_id.strip():
            raise ValueError("Conversation ID must not be empty")

        if not self.title.strip():
            raise ValueError("Title must not be empty")

        for timestamp in (self.created_at, self.updated_at):
            if timestamp.utcoffset() is None:
                raise ValueError(
                    "Timestamps must be timezone-aware"
                )

        if self.updated_at < self.created_at:
            raise ValueError(
                "Updated time cannot precede creation time"
            )