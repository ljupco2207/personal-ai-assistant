
from typing import Any


class ContextManager:
    def __init__(
        self,
        max_turns: int = 10,
    ) -> None:
        if max_turns < 1:
            raise ValueError(
                "max_turns must be at least 1"
            )

        self.max_turns = max_turns

    def trim(
        self,
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """
        Keep the most recent complete user turns.

        Assumes history contains completed turns
        produced by Agent.run().
        """
        turn_starts: list[int] = []

        for index, message in enumerate(messages):
            if (
                message["role"] == "user"
                and isinstance(message["content"], str)
            ):
                turn_starts.append(index)

        if len(turn_starts) <= self.max_turns:
            return messages.copy()

        start_index = turn_starts[-self.max_turns]

        return messages[start_index:]
