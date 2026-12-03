
from dataclasses import replace
from datetime import datetime, timezone

import pytest

from personal_ai_assistant.memory.conversation_record import (
    ConversationRecord,
)
from personal_ai_assistant.memory.conversation_summary import (
    ConversationSummary,
)
from personal_ai_assistant.memory.sqlite_conversation_store import (
    SQLiteConversationStore,
)
from personal_ai_assistant.memory.sqlite_summary_store import (
    SQLiteSummaryStore,
    SummaryConflictError,
)


@pytest.fixture
def database(tmp_path):

    path = tmp_path / "assistant.db"

    conversation_store = SQLiteConversationStore(path)

    record = ConversationRecord(
        user_id="user_1",
        conversation_id="conversation_1",
    )

    messages = []

    for index in range(10):
        messages.extend([
            {
                "role": "user",
                "content": f"Question {index}",
            },
            {
                "role": "assistant",
                "content": f"Answer {index}",
            },
        ])

    conversation_store.save(record, messages)

    return path, conversation_store


@pytest.fixture
def store(database):
    path, _ = database
    return SQLiteSummaryStore(path)


@pytest.fixture
def summary():
    return ConversationSummary(
        user_id="user_1",
        conversation_id="conversation_1",
        content="User prefers Swift.",
        summarized_message_count=4,
    )


def updated_summary(summary, **overrides):

    fields = {
        "content": "User prefers Swift and Python.",
        "summarized_message_count": 8,
        "version": summary.version + 1,
        "updated_at": datetime.now(timezone.utc),
    }

    fields.update(overrides)

    return replace(summary, **fields)


class TestSQLiteSummaryStore:

    def test_save_and_get(self, store, summary):
        store.save(summary)

        assert store.get(
            "user_1", "conversation_1"
        ) == summary

    def test_missing_summary(self, store):
        assert store.get(
            "user_1", "conversation_1"
        ) is None

    def test_persistence_after_restart(
        self, database, store, summary
    ):
        store.save(summary)

        path, _ = database

        reopened = SQLiteSummaryStore(path)

        assert reopened.get(
            "user_1", "conversation_1"
        ) == summary

    def test_incremental_update(self, store, summary):
        store.save(summary)

        updated = updated_summary(summary)

        store.save(updated)

        assert store.get(
            "user_1", "conversation_1"
        ) == updated

    def test_user_isolation(self, store, summary):
        store.save(summary)

        assert store.get(
            "user_2", "conversation_1"
        ) is None

    def test_wrong_owner_cannot_save(
        self, store, summary
    ):
        with pytest.raises(PermissionError):
            store.save(
                replace(summary, user_id="user_2")
            )

    def test_missing_conversation_rejected(
        self, store, summary
    ):
        with pytest.raises(PermissionError):
            store.save(
                replace(
                    summary,
                    conversation_id="missing",
                )
            )

    def test_initial_version_must_be_one(
        self, store, summary
    ):
        with pytest.raises(SummaryConflictError):
            store.save(
                replace(summary, version=2)
            )

    def test_stale_version_rejected(
        self, store, summary
    ):
        store.save(summary)

        updated = updated_summary(summary)
        store.save(updated)

        with pytest.raises(SummaryConflictError):
            store.save(updated)

    def test_version_gap_rejected(
        self, store, summary
    ):
        store.save(summary)

        with pytest.raises(SummaryConflictError):
            store.save(
                updated_summary(summary, version=3)
            )

    @pytest.mark.parametrize("count", [2, 4])
    def test_coverage_must_increase(
        self, store, summary, count
    ):
        store.save(summary)

        with pytest.raises(SummaryConflictError):
            store.save(
                updated_summary(
                    summary,
                    summarized_message_count=count,
                )
            )

    def test_coverage_cannot_exceed_history(
        self, store, summary
    ):
        with pytest.raises(ValueError):
            store.save(
                replace(
                    summary,
                    summarized_message_count=21,
                )
            )

    def test_creation_time_preserved(
        self, store, summary
    ):
        store.save(summary)

        updated = updated_summary(summary)

        store.save(updated)

        result = store.get(
            "user_1", "conversation_1"
        )

        assert result.created_at == summary.created_at

    def test_failed_update_preserves_summary(
        self, store, summary
    ):
        store.save(summary)

        with pytest.raises(SummaryConflictError):
            store.save(
                updated_summary(summary, version=10)
            )

        assert store.get(
            "user_1", "conversation_1"
        ) == summary

    def test_delete_summary(self, store, summary):
        store.save(summary)

        assert store.delete(
            "user_1", "conversation_1"
        )

        assert store.get(
            "user_1", "conversation_1"
        ) is None

    def test_delete_missing_summary(self, store):
        assert not store.delete(
            "user_1", "conversation_1"
        )

    def test_wrong_owner_cannot_delete(
        self, store, summary
    ):
        store.save(summary)

        assert not store.delete(
            "user_2", "conversation_1"
        )

        assert store.get(
            "user_1", "conversation_1"
        ) == summary

    def test_delete_summary_preserves_messages(
        self, database, store, summary
    ):
        _, conversation_store = database

        store.save(summary)

        store.delete(
            "user_1", "conversation_1"
        )

        messages = conversation_store.load_messages(
            "user_1", "conversation_1"
        )

        assert len(messages) == 20

    def test_conversation_delete_cascades(
        self, database, store, summary
    ):
        import sqlite3

        path, conversation_store = database

        store.save(summary)

        conversation_store.delete(
            "user_1", "conversation_1"
        )

        with sqlite3.connect(path) as connection:
            count = connection.execute("""
                SELECT COUNT(*)
                FROM conversation_summaries
            """).fetchone()[0]

        assert count == 0

    def test_unicode_summary(self, store, summary):
        updated = replace(
            summary,
            content="Корисникот претпочита Swift. 🚀",
        )

        store.save(updated)

        assert store.get(
            "user_1", "conversation_1"
        ).content == updated.content
