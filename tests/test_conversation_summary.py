
from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timedelta, timezone

import pytest

from personal_ai_assistant.memory.conversation_summary import (
    ConversationSummary,
)


@pytest.fixture
def summary():
    return ConversationSummary(
        user_id="user_1",
        conversation_id="conversation_1",
        content="User prefers Swift.",
        summarized_message_count=10,
    )


class TestConversationSummary:

    def test_valid_summary(self, summary):
        assert summary.user_id == "user_1"
        assert summary.conversation_id == "conversation_1"
        assert summary.content == "User prefers Swift."
        assert summary.summarized_message_count == 10

    def test_default_version(self, summary):
        assert summary.version == 1

    def test_default_timestamps(self, summary):
        assert summary.created_at.tzinfo is not None
        assert summary.updated_at.tzinfo is not None
        assert summary.updated_at >= summary.created_at

    @pytest.mark.parametrize(
        "field",
        ["user_id", "conversation_id", "content"],
    )
    def test_empty_fields_rejected(self, summary, field):
        with pytest.raises(ValueError):
            replace(summary, **{field: "   "})

    @pytest.mark.parametrize(
        "count",
        [0, -1, True, 1.5],
    )
    def test_invalid_message_count(self, summary, count):
        with pytest.raises(ValueError):
            replace(
                summary,
                summarized_message_count=count,
            )

    @pytest.mark.parametrize(
        "version",
        [0, -1, True, 1.5],
    )
    def test_invalid_version(self, summary, version):
        with pytest.raises(ValueError):
            replace(summary, version=version)

    @pytest.mark.parametrize(
        "field",
        ["created_at", "updated_at"],
    )
    def test_naive_timestamp_rejected(self, summary, field):
        with pytest.raises(ValueError):
            replace(
                summary,
                **{field: datetime.now()},
            )

    def test_invalid_timestamp_order(self, summary):
        with pytest.raises(ValueError):
            replace(
                summary,
                updated_at=(
                    summary.created_at
                    - timedelta(seconds=1)
                ),
            )

    def test_summary_is_immutable(self, summary):
        with pytest.raises(FrozenInstanceError):
            summary.content = "Changed"

    def test_create_updated_version(self, summary):
        updated = replace(
            summary,
            content="User prefers Swift and Python.",
            summarized_message_count=20,
            version=2,
            updated_at=datetime.now(timezone.utc),
        )

        assert updated.version == 2
        assert updated.summarized_message_count == 20
        assert updated.created_at == summary.created_at

        assert summary.version == 1
        assert summary.summarized_message_count == 10
