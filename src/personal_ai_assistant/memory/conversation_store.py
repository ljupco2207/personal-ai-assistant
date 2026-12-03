from typing import Any, Protocol

from personal_ai_assistant.memory.conversation_record import (
    ConversationRecord,
)


class ConversationStore(Protocol):

    def save(
        self,
        conversation: ConversationRecord,
        messages: list[dict[str, Any]],
    ) -> None:
        ...

    def get(
        self,
        user_id: str,
        conversation_id: str,
    ) -> ConversationRecord | None:
        ...

    def load_messages(
        self,
        user_id: str,
        conversation_id: str,
    ) -> list[dict[str, Any]]:
        ...

    def list_conversations(
        self,
        user_id: str,
    ) -> list[ConversationRecord]:
        ...

    def delete(
        self,
        user_id: str,
        conversation_id: str,
    ) -> bool:
        ...