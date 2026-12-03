
from typing import Any, Protocol


class ConversationSummarizer(Protocol):

    async def summarize(
        self,
        messages: list[dict[str, Any]],
        previous_summary: str | None = None,
    ) -> str:
        """
        Generate an updated conversation summary.

        Messages contain newly selected historical turns.
        Previous summary contains already compressed history.
        """
        ...
