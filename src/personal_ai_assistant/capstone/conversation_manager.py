
from personal_ai_assistant.capstone.conversation import (
    Conversation,
)


class ConversationManager:
    def __init__(self) -> None:
        self._conversations: dict[str, Conversation] = {}

    def create(self) -> Conversation:
        conversation = Conversation()

        self._conversations[conversation.id] = conversation

        return conversation

    def get(
        self,
        conversation_id: str,
    ) -> Conversation | None:
        return self._conversations.get(conversation_id)

    def delete(self, conversation_id: str) -> bool:
        return (
            self._conversations.pop(
                conversation_id,
                None,
            )
            is not None
        )

    def list_ids(self) -> list[str]:
        return list(self._conversations.keys())
