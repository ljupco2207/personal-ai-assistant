
from typing import Any, Protocol


class TokenCounter(Protocol):
    """Interface for token-counting implementations."""

    def count_text(self, text: str) -> int:
        ...

    def count_message(
        self,
        message: dict[str, Any],
    ) -> int:
        ...

    def count_messages(
        self,
        messages: list[dict[str, Any]],
    ) -> int:
        ...

    def count_value(self, value: Any) -> int:
        ...
