
from dataclasses import dataclass, field
from datetime import datetime, timezone


@dataclass(frozen=True)
class ConversationSummary:
    user_id: str
    conversation_id: str
    content: str
    summarized_message_count: int
    version: int = 1

    created_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    updated_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    def __post_init__(self) -> None:

        if not self.user_id.strip():
            raise ValueError("user_id must not be empty")

        if not self.conversation_id.strip():
            raise ValueError(
                "conversation_id must not be empty"
            )

        if not self.content.strip():
            raise ValueError("Summary must not be empty")

        if (
            isinstance(self.summarized_message_count, bool)
            or not isinstance(
                self.summarized_message_count, int
            )
            or self.summarized_message_count < 1
        ):
            raise ValueError(
                "summarized_message_count must be "
                "a positive integer"
            )

        if (
            isinstance(self.version, bool)
            or not isinstance(self.version, int)
            or self.version < 1
        ):
            raise ValueError(
                "version must be a positive integer"
            )

        for timestamp in (
            self.created_at,
            self.updated_at,
        ):
            if (
                timestamp.tzinfo is None
                or timestamp.utcoffset() is None
            ):
                raise ValueError(
                    "Timestamps must be timezone-aware"
                )

        if self.updated_at < self.created_at:
            raise ValueError(
                "updated_at must not precede created_at"
            )
