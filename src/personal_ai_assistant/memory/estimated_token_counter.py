
import json
import math
from typing import Any


class EstimatedTokenCounter:
    """
    Estimate token usage without external API calls.

    Supports plain text, structured messages,
    tool definitions and Pydantic content blocks.
    """

    def __init__(
        self,
        characters_per_token: float = 3.0,
        message_overhead: int = 4,
    ) -> None:
        if (
            not math.isfinite(characters_per_token)
            or characters_per_token <= 0
        ):
            raise ValueError(
                "characters_per_token must be positive and finite"
            )

        if message_overhead < 0:
            raise ValueError(
                "message_overhead must not be negative"
            )

        self.characters_per_token = characters_per_token
        self.message_overhead = message_overhead

    def count_text(self, text: str) -> int:
        if not text:
            return 0

        byte_count = len(text.encode("utf-8"))

        return math.ceil(
            byte_count / self.characters_per_token
        )

    def count_value(self, value: Any) -> int:
        serialized = json.dumps(
            value,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
            default=self._json_default,
        )

        return self.count_text(serialized)

    def count_message(
        self,
        message: dict[str, Any],
    ) -> int:
        return (
            self.count_value(message)
            + self.message_overhead
        )

    def count_messages(
        self,
        messages: list[dict[str, Any]],
    ) -> int:
        return sum(
            self.count_message(message)
            for message in messages
        )

    @staticmethod
    def _json_default(value: Any) -> Any:
        model_dump = getattr(value, "model_dump", None)

        if callable(model_dump):
            return model_dump(
                mode="json",
                exclude_none=True,
            )

        raise TypeError(
            f"Unsupported value type: {type(value).__name__}"
        )
