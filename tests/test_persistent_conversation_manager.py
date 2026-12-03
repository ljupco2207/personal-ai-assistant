from datetime import datetime, timezone

import pytest

from personal_ai_assistant.memory.persistent_conversation_manager import (
    PersistentConversationManager,
)
from personal_ai_assistant.memory.sqlite_conversation_store import (
    SQLiteConversationStore,
)


@pytest.fixture
def store(tmp_path):
    return SQLiteConversationStore(
        tmp_path / "assistant.db"
    )


@pytest.fixture
def manager(store):
    return PersistentConversationManager(
        store=store,
        user_id="user_1",
    )


@pytest.fixture
def conversation(manager):
    conversation = manager.create()

    conversation.add_user_message("What is RAG?")
    conversation.add_assistant_message(
        "Retrieval-Augmented Generation."
    )

    return conversation


# ==========================================
# Initialization and creation
# ==========================================


@pytest.mark.parametrize("user_id", ["", "   "])
def test_invalid_user_id(store, user_id):
    with pytest.raises(ValueError):
        PersistentConversationManager(
            store=store,
            user_id=user_id,
        )


def test_create_conversation(manager):
    conversation = manager.create()

    assert conversation.id
    assert conversation.messages == []


def test_create_unique_conversations(manager):
    first = manager.create()
    second = manager.create()

    assert first.id != second.id


def test_create_does_not_persist(manager):
    manager.create()

    assert manager.list_conversations() == []


# ==========================================
# Save and restore
# ==========================================


def test_save_conversation(manager, conversation):
    manager.save(conversation)

    records = manager.list_conversations()

    assert len(records) == 1
    assert records[0].conversation_id == conversation.id
    assert records[0].user_id == "user_1"


def test_resume_conversation(manager, conversation):
    manager.save(conversation)

    restored = manager.resume(conversation.id)

    assert restored is not None
    assert restored.id == conversation.id
    assert restored.messages == conversation.messages


def test_resume_missing_conversation(manager):
    assert manager.resume("missing") is None


def test_save_updated_conversation(manager, conversation):
    manager.save(conversation)

    conversation.add_user_message("Explain embeddings.")
    conversation.add_assistant_message(
        "Embeddings represent data as vectors."
    )

    manager.save(conversation)

    restored = manager.resume(conversation.id)

    assert restored is not None
    assert restored.messages == conversation.messages
    assert len(restored.messages) == 4
    assert len(manager.list_conversations()) == 1


def test_save_preserves_created_at(manager, conversation):
    manager.save(conversation)

    original = manager.list_conversations()[0]

    conversation.add_user_message("Another question")
    manager.save(conversation)

    updated = manager.list_conversations()[0]

    assert updated.created_at == original.created_at
    assert updated.updated_at >= original.updated_at


def test_save_updates_timestamp(manager, conversation):
    manager.save(conversation)

    before = datetime.now(timezone.utc)

    manager.save(conversation)

    updated = manager.list_conversations()[0]

    assert updated.updated_at >= before


def test_resume_returns_independent_instance(
    manager,
    conversation,
):
    manager.save(conversation)

    restored = manager.resume(conversation.id)

    assert restored is not None
    assert restored is not conversation

    restored.add_user_message("New message")

    assert len(conversation.messages) == 2
    assert len(restored.messages) == 3


# ==========================================
# Conversation titles
# ==========================================


def test_title_from_first_user_message(
    manager,
    conversation,
):
    manager.save(conversation)

    record = manager.list_conversations()[0]

    assert record.title == "What is RAG?"


def test_empty_conversation_title(manager):
    conversation = manager.create()

    manager.save(conversation)

    assert (
        manager.list_conversations()[0].title
        == "New conversation"
    )


def test_long_title_is_truncated(manager):
    conversation = manager.create()

    conversation.add_user_message("A" * 100)

    manager.save(conversation)

    record = manager.list_conversations()[0]

    assert record.title == "A" * 60


def test_title_is_preserved_after_update(
    manager,
    conversation,
):
    manager.save(conversation)

    conversation.add_user_message("New topic")
    manager.save(conversation)

    assert (
        manager.list_conversations()[0].title
        == "What is RAG?"
    )


# ==========================================
# Structured tool messages
# ==========================================


def test_restore_structured_tool_messages(manager):
    conversation = manager.create()

    conversation.add_user_message("What time is it?")

    conversation.add_assistant_message([
        {
            "type": "tool_use",
            "id": "tool_123",
            "name": "get_current_time",
            "input": {},
        }
    ])

    conversation.add_tool_results([
        {
            "type": "tool_result",
            "tool_use_id": "tool_123",
            "content": "10:30 AM",
        }
    ])

    conversation.add_assistant_message(
        "It is 10:30 AM."
    )

    manager.save(conversation)

    restored = manager.resume(conversation.id)

    assert restored is not None
    assert restored.messages == conversation.messages


# ==========================================
# Persistence across instances
# ==========================================


def test_restore_after_restart(tmp_path):
    path = tmp_path / "assistant.db"

    first_manager = PersistentConversationManager(
        store=SQLiteConversationStore(path),
        user_id="user_1",
    )

    conversation = first_manager.create()

    conversation.add_user_message(
        "My preferred language is Python."
    )

    first_manager.save(conversation)

    second_manager = PersistentConversationManager(
        store=SQLiteConversationStore(path),
        user_id="user_1",
    )

    restored = second_manager.resume(conversation.id)

    assert restored is not None
    assert restored.id == conversation.id
    assert restored.messages == conversation.messages


# ==========================================
# Deletion
# ==========================================


def test_delete_conversation(manager, conversation):
    manager.save(conversation)

    assert manager.delete(conversation.id) is True
    assert manager.resume(conversation.id) is None
    assert manager.list_conversations() == []


def test_delete_missing_conversation(manager):
    assert manager.delete("missing") is False


# ==========================================
# User isolation
# ==========================================


def test_user_isolation_resume(
    store,
    manager,
    conversation,
):
    manager.save(conversation)

    another_manager = PersistentConversationManager(
        store=store,
        user_id="user_2",
    )

    assert another_manager.resume(conversation.id) is None


def test_user_isolation_list(
    store,
    manager,
    conversation,
):
    manager.save(conversation)

    another_manager = PersistentConversationManager(
        store=store,
        user_id="user_2",
    )

    assert another_manager.list_conversations() == []


def test_user_isolation_delete(
    store,
    manager,
    conversation,
):
    manager.save(conversation)

    another_manager = PersistentConversationManager(
        store=store,
        user_id="user_2",
    )

    assert another_manager.delete(conversation.id) is False
    assert manager.resume(conversation.id) is not None


def test_user_isolation_save(
    store,
    manager,
    conversation,
):
    manager.save(conversation)

    another_manager = PersistentConversationManager(
        store=store,
        user_id="user_2",
    )

    with pytest.raises(PermissionError):
        another_manager.save(conversation)

    restored = manager.resume(conversation.id)

    assert restored is not None
    assert restored.messages == conversation.messages