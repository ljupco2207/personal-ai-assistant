import sqlite3

from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from pydantic import BaseModel

from personal_ai_assistant.memory.conversation_record import (
    ConversationRecord,
)
from personal_ai_assistant.memory.sqlite_conversation_store import (
    SQLiteConversationStore,
)


@pytest.fixture
def database_path(tmp_path):
    return tmp_path / "assistant.db"


@pytest.fixture
def store(database_path):
    return SQLiteConversationStore(database_path)


@pytest.fixture
def conversation():
    return ConversationRecord(
        user_id="user_1",
        title="AI Engineering",
    )


@pytest.fixture
def messages():
    return [
        {
            "role": "user",
            "content": "What is RAG?",
        },
        {
            "role": "assistant",
            "content": "Retrieval-Augmented Generation.",
        },
    ]


# ==========================================
# ConversationRecord tests
# ==========================================


def test_conversation_defaults():
    record = ConversationRecord(user_id="user_1")

    assert record.conversation_id
    assert record.title == "New conversation"
    assert record.created_at.utcoffset() is not None
    assert record.updated_at >= record.created_at


def test_unique_conversation_ids():
    first = ConversationRecord(user_id="user_1")
    second = ConversationRecord(user_id="user_1")

    assert first.conversation_id != second.conversation_id


@pytest.mark.parametrize(
    "field_name",
    ["user_id", "conversation_id", "title"],
)
@pytest.mark.parametrize("value", ["", "   "])
def test_invalid_required_fields(
    conversation,
    field_name,
    value,
):
    with pytest.raises(ValueError):
        replace(
            conversation,
            **{field_name: value},
        )


@pytest.mark.parametrize(
    "field_name",
    ["created_at", "updated_at"],
)
def test_naive_timestamp(conversation, field_name):
    with pytest.raises(ValueError):
        replace(
            conversation,
            **{field_name: datetime.now()},
        )


def test_invalid_timestamp_order(conversation):
    with pytest.raises(ValueError):
        replace(
            conversation,
            updated_at=(
                conversation.created_at
                - timedelta(seconds=1)
            ),
        )


# ==========================================
# Persistence tests
# ==========================================


def test_database_created(store, database_path):
    assert database_path.exists()


def test_save_and_get(store, conversation, messages):
    store.save(conversation, messages)

    result = store.get(
        conversation.user_id,
        conversation.conversation_id,
    )

    assert result == conversation


def test_save_and_load_messages(
    store,
    conversation,
    messages,
):
    store.save(conversation, messages)

    result = store.load_messages(
        conversation.user_id,
        conversation.conversation_id,
    )

    assert result == messages


def test_persistence_after_restart(
    store,
    database_path,
    conversation,
    messages,
):
    store.save(conversation, messages)

    restored_store = SQLiteConversationStore(
        database_path
    )

    assert restored_store.get(
        conversation.user_id,
        conversation.conversation_id,
    ) == conversation

    assert restored_store.load_messages(
        conversation.user_id,
        conversation.conversation_id,
    ) == messages


def test_save_empty_conversation(store, conversation):
    store.save(conversation, [])

    assert store.get(
        conversation.user_id,
        conversation.conversation_id,
    ) == conversation

    assert store.load_messages(
        conversation.user_id,
        conversation.conversation_id,
    ) == []


def test_missing_conversation(store):
    assert store.get("user_1", "missing") is None


def test_missing_messages(store):
    assert store.load_messages(
        "user_1",
        "missing",
    ) == []


def test_update_conversation(
    store,
    conversation,
    messages,
):
    store.save(conversation, messages)

    updated = replace(
        conversation,
        title="Updated title",
        updated_at=(
            conversation.updated_at
            + timedelta(seconds=1)
        ),
    )

    store.save(updated, messages)

    assert store.get(
        updated.user_id,
        updated.conversation_id,
    ) == updated


def test_replace_message_snapshot(
    store,
    conversation,
    messages,
):
    store.save(conversation, messages)

    updated_messages = messages + [
        {
            "role": "user",
            "content": "Explain embeddings.",
        },
        {
            "role": "assistant",
            "content": "Embeddings represent data as vectors.",
        },
    ]

    store.save(conversation, updated_messages)

    assert store.load_messages(
        conversation.user_id,
        conversation.conversation_id,
    ) == updated_messages


def test_replace_messages_with_empty_history(
    store,
    conversation,
    messages,
):
    store.save(conversation, messages)
    store.save(conversation, [])

    assert store.load_messages(
        conversation.user_id,
        conversation.conversation_id,
    ) == []


def test_repeated_save_does_not_duplicate_messages(
    store,
    conversation,
    messages,
):
    store.save(conversation, messages)
    store.save(conversation, messages)

    assert store.load_messages(
        conversation.user_id,
        conversation.conversation_id,
    ) == messages


def test_list_conversations(store, conversation):
    second = ConversationRecord(
        user_id=conversation.user_id,
        title="Python",
    )

    store.save(conversation, [])
    store.save(second, [])

    result = store.list_conversations(
        conversation.user_id
    )

    assert len(result) == 2

    assert {
        record.conversation_id
        for record in result
    } == {
        conversation.conversation_id,
        second.conversation_id,
    }


def test_conversations_sorted_by_updated_at(
    store,
    conversation,
):
    newer = replace(
        conversation,
        conversation_id="newer",
        updated_at=(
            conversation.updated_at
            + timedelta(seconds=1)
        ),
    )

    store.save(newer, [])
    store.save(conversation, [])

    assert store.list_conversations(
        conversation.user_id
    ) == [newer, conversation]


def test_empty_conversation_list(store):
    assert store.list_conversations("user_1") == []


# ==========================================
# Structured message tests
# ==========================================


def test_structured_tool_messages(store, conversation):
    messages = [
        {
            "role": "user",
            "content": "What time is it?",
        },
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "tool_123",
                    "name": "get_current_time",
                    "input": {},
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "tool_123",
                    "content": "10:30 AM",
                }
            ],
        },
        {
            "role": "assistant",
            "content": "It is 10:30 AM.",
        },
    ]

    store.save(conversation, messages)

    assert store.load_messages(
        conversation.user_id,
        conversation.conversation_id,
    ) == messages


def test_unicode_content(store, conversation):
    messages = [
        {
            "role": "user",
            "content": "Здраво! 日本語 😊",
        }
    ]

    store.save(conversation, messages)

    assert store.load_messages(
        conversation.user_id,
        conversation.conversation_id,
    ) == messages


def test_pydantic_content_serialization(
    store,
    conversation,
):
    class TextBlock(BaseModel):
        type: str = "text"
        text: str

    messages = [
        {
            "role": "assistant",
            "content": [
                TextBlock(text="Hello")
            ],
        }
    ]

    store.save(conversation, messages)

    assert store.load_messages(
        conversation.user_id,
        conversation.conversation_id,
    ) == [
        {
            "role": "assistant",
            "content": [
                {
                    "type": "text",
                    "text": "Hello",
                }
            ],
        }
    ]


def test_invalid_message_role(store, conversation):
    with pytest.raises(ValueError):
        store.save(
            conversation,
            [
                {
                    "role": "invalid",
                    "content": "Hello",
                }
            ],
        )


def test_unsupported_content(store, conversation):
    with pytest.raises(TypeError):
        store.save(
            conversation,
            [
                {
                    "role": "user",
                    "content": object(),
                }
            ],
        )


def test_non_finite_json_content(store, conversation):
    with pytest.raises(ValueError):
        store.save(
            conversation,
            [
                {
                    "role": "user",
                    "content": float("nan"),
                }
            ],
        )


# ==========================================
# Deletion tests
# ==========================================


def test_delete_conversation(
    store,
    conversation,
    messages,
):
    store.save(conversation, messages)

    assert store.delete(
        conversation.user_id,
        conversation.conversation_id,
    ) is True

    assert store.get(
        conversation.user_id,
        conversation.conversation_id,
    ) is None


def test_cascade_delete_messages(
    store,
    database_path,
    conversation,
    messages,
):
    store.save(conversation, messages)

    store.delete(
        conversation.user_id,
        conversation.conversation_id,
    )

    connection = sqlite3.connect(database_path)

    try:
        count = connection.execute(
            """
            SELECT COUNT(*)
            FROM conversation_messages
            WHERE conversation_id = ?
            """,
            (conversation.conversation_id,),
        ).fetchone()[0]

        assert count == 0

    finally:
        connection.close()


def test_delete_missing_conversation(store):
    assert store.delete("user_1", "missing") is False


# ==========================================
# User isolation tests
# ==========================================


def test_user_isolation_get(store, conversation):
    store.save(conversation, [])

    assert store.get(
        "user_2",
        conversation.conversation_id,
    ) is None


def test_user_isolation_load(
    store,
    conversation,
    messages,
):
    store.save(conversation, messages)

    assert store.load_messages(
        "user_2",
        conversation.conversation_id,
    ) == []


def test_user_isolation_list(store, conversation):
    store.save(conversation, [])

    assert store.list_conversations("user_2") == []


def test_user_isolation_delete(store, conversation):
    store.save(conversation, [])

    assert store.delete(
        "user_2",
        conversation.conversation_id,
    ) is False

    assert store.get(
        conversation.user_id,
        conversation.conversation_id,
    ) == conversation


def test_user_isolation_overwrite(
    store,
    conversation,
    messages,
):
    store.save(conversation, messages)

    unauthorized = replace(
        conversation,
        user_id="user_2",
        title="Unauthorized update",
    )

    with pytest.raises(PermissionError):
        store.save(unauthorized, [])

    assert store.get(
        conversation.user_id,
        conversation.conversation_id,
    ) == conversation

    assert store.load_messages(
        conversation.user_id,
        conversation.conversation_id,
    ) == messages


def test_sql_injection_input(
    store,
    conversation,
    messages,
):
    store.save(conversation, messages)

    malicious_user_id = "' OR 1=1 --"

    assert store.list_conversations(
        malicious_user_id
    ) == []

    assert store.delete(
        malicious_user_id,
        conversation.conversation_id,
    ) is False


# ==========================================
# Transaction tests
# ==========================================


def test_transaction_rollback(
    store,
    database_path,
    conversation,
    messages,
):
    store.save(conversation, messages)

    connection = sqlite3.connect(database_path)

    try:
        connection.execute(
            """
            CREATE TRIGGER reject_message
            BEFORE INSERT ON conversation_messages
            WHEN NEW.position = 1
            BEGIN
                SELECT RAISE(ABORT, 'Simulated failure');
            END;
            """
        )

        connection.commit()

    finally:
        connection.close()

    updated = replace(
        conversation,
        title="Updated conversation",
        updated_at=(
            conversation.updated_at
            + timedelta(seconds=1)
        ),
    )

    updated_messages = [
        {
            "role": "user",
            "content": "New question",
        },
        {
            "role": "assistant",
            "content": "New answer",
        },
    ]

    with pytest.raises(sqlite3.IntegrityError):
        store.save(updated, updated_messages)

    assert store.get(
        conversation.user_id,
        conversation.conversation_id,
    ) == conversation

    assert store.load_messages(
        conversation.user_id,
        conversation.conversation_id,
    ) == messages


def test_serialization_failure_preserves_history(
    store,
    conversation,
    messages,
):
    store.save(conversation, messages)

    with pytest.raises(TypeError):
        store.save(
            conversation,
            [
                {
                    "role": "user",
                    "content": object(),
                }
            ],
        )

    assert store.load_messages(
        conversation.user_id,
        conversation.conversation_id,
    ) == messages