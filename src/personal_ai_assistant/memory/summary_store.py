
from typing import Protocol

from personal_ai_assistant.memory.conversation_summary import (
    ConversationSummary,
)


class SummaryStore(Protocol):

    def save(
        self,
        summary: ConversationSummary,
    ) -> None:
        ...

    def get(
        self,
        user_id: str,
        conversation_id: str,
    ) -> ConversationSummary | None:
        ...

    def delete(
        self,
        user_id: str,
        conversation_id: str,
    ) -> bool:
        ...
