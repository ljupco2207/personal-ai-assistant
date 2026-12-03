from dataclasses import replace
from datetime import datetime, timezone

from personal_ai_assistant.capstone.conversation import (
    Conversation,
)
from personal_ai_assistant.memory.conversation_record import (
    ConversationRecord,
)
from personal_ai_assistant.memory.conversation_store import (
    ConversationStore,
)


class PersistentConversationManager:

    def __init__(
        self,
        store: ConversationStore,
        user_id: str,
    ) -> None:
        if not user_id.strip():
            raise ValueError("User ID must not be empty")

        self._store = store
        self._user_id = user_id

    @property
    def user_id(self) -> str:
        return self._user_id

    def create(self) -> Conversation:
        return Conversation()

    def save(self, conversation: Conversation) -> None:
        existing = self._store.get(
            user_id=self._user_id,
            conversation_id=conversation.id,
        )

        now = datetime.now(timezone.utc)

        if existing is None:
            record = ConversationRecord(
                user_id=self._user_id,
                conversation_id=conversation.id,
                title=self._generate_title(conversation),
                created_at=now,
                updated_at=now,
            )
        else:
            record = replace(
                existing,
                updated_at=now,
            )

        self._store.save(
            conversation=record,
            messages=conversation.messages,
        )

    def resume(
        self,
        conversation_id: str,
    ) -> Conversation | None:

        record = self._store.get(
            user_id=self._user_id,
            conversation_id=conversation_id,
        )

        if record is None:
            return None

        messages = self._store.load_messages(
            user_id=self._user_id,
            conversation_id=conversation_id,
        )

        return Conversation(
            id=record.conversation_id,
            messages=messages,
        )

    def list_conversations(
        self,
    ) -> list[ConversationRecord]:

        return self._store.list_conversations(
            user_id=self._user_id,
        )

    def delete(self, conversation_id: str) -> bool:
        return self._store.delete(
            user_id=self._user_id,
            conversation_id=conversation_id,
        )

    @staticmethod
    def _generate_title(
        conversation: Conversation,
    ) -> str:

        for message in conversation.messages:
            if (
                message["role"] == "user"
                and isinstance(message["content"], str)
            ):
                content = message["content"].strip()

                if content:
                    return content[:60]

        return "New conversation"