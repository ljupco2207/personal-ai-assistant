
from personal_ai_assistant.capstone.conversation_manager import (
    ConversationManager,
)


def test_create_conversation():
    manager = ConversationManager()

    conversation = manager.create()

    assert conversation.id
    assert conversation.messages == []
    assert manager.get(conversation.id) is conversation


def test_conversations_have_independent_history():
    manager = ConversationManager()

    conversation_a = manager.create()
    conversation_b = manager.create()

    conversation_a.add_user_message("My name is Alex")
    conversation_b.add_user_message("My name is Sarah")

    assert conversation_a.id != conversation_b.id

    assert conversation_a.messages == [
        {
            "role": "user",
            "content": "My name is Alex",
        }
    ]

    assert conversation_b.messages == [
        {
            "role": "user",
            "content": "My name is Sarah",
        }
    ]


def test_delete_conversation():
    manager = ConversationManager()

    conversation = manager.create()

    assert manager.delete(conversation.id) is True
    assert manager.get(conversation.id) is None

    assert manager.delete(conversation.id) is False


def test_list_conversations():
    manager = ConversationManager()

    first = manager.create()
    second = manager.create()

    assert manager.list_ids() == [
        first.id,
        second.id,
    ]
