from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timedelta, timezone

import pytest

from personal_ai_assistant.memory.memory_type import MemoryType
from personal_ai_assistant.memory.memory_record import MemoryRecord
from personal_ai_assistant.memory.in_memory_memory_store import (
    InMemoryMemoryStore,
)


@pytest.fixture
def memory() -> MemoryRecord:
    return MemoryRecord(
        user_id="user_1",
        memory_type=MemoryType.SEMANTIC,
        key="preferred_language",
        content="Python",
    )


@pytest.fixture
def store() -> InMemoryMemoryStore:
    return InMemoryMemoryStore()


# ==========================================
# MemoryType tests
# ==========================================


@pytest.mark.parametrize(
    "memory_type, expected",
    [
        (MemoryType.SEMANTIC, "semantic"),
        (MemoryType.EPISODIC, "episodic"),
        (MemoryType.PROCEDURAL, "procedural"),
    ],
)
def test_memory_type_values(memory_type, expected):
    assert memory_type.value == expected


# ==========================================
# MemoryRecord tests
# ==========================================


def test_memory_defaults(memory):
    assert memory.memory_id
    assert memory.importance == 0.5
    assert memory.confidence == 1.0
    assert memory.is_active is True
    assert memory.expires_at is None
    assert memory.source_conversation_id is None


def test_unique_memory_ids(memory):
    another = MemoryRecord(
        user_id=memory.user_id,
        memory_type=memory.memory_type,
        key=memory.key,
        content=memory.content,
    )

    assert memory.memory_id != another.memory_id


@pytest.mark.parametrize(
    "field_name",
    ["user_id", "key", "content"],
)
@pytest.mark.parametrize("value", ["", "   "])
def test_empty_required_fields(memory, field_name, value):
    with pytest.raises(ValueError):
        replace(memory, **{field_name: value})


@pytest.mark.parametrize(
    "field_name",
    ["importance", "confidence"],
)
@pytest.mark.parametrize(
    "value",
    [-0.1, 1.1, float("nan"), float("inf")],
)
def test_invalid_scores(memory, field_name, value):
    with pytest.raises(ValueError):
        replace(memory, **{field_name: value})


@pytest.mark.parametrize(
    "field_name",
    ["importance", "confidence"],
)
@pytest.mark.parametrize("value", [0.0, 1.0])
def test_valid_score_boundaries(memory, field_name, value):
    updated = replace(memory, **{field_name: value})

    assert getattr(updated, field_name) == value


@pytest.mark.parametrize(
    "field_name",
    ["created_at", "updated_at", "expires_at"],
)
def test_naive_timestamp_rejected(memory, field_name):
    with pytest.raises(ValueError):
        replace(
            memory,
            **{field_name: datetime.now()},
        )


def test_updated_at_before_created_at(memory):
    with pytest.raises(ValueError):
        replace(
            memory,
            updated_at=memory.created_at - timedelta(seconds=1),
        )


def test_memory_is_immutable(memory):
    with pytest.raises(FrozenInstanceError):
        memory.content = "TypeScript"


def test_replace_preserves_identity(memory):
    updated = replace(
        memory,
        content="TypeScript",
        updated_at=memory.updated_at + timedelta(seconds=1),
    )

    assert updated.memory_id == memory.memory_id
    assert updated.created_at == memory.created_at
    assert updated.content == "TypeScript"
    assert memory.content == "Python"


# ==========================================
# Memory lifecycle tests
# ==========================================


def test_memory_without_expiration(memory):
    assert memory.is_expired() is False
    assert memory.is_available() is True


def test_expired_memory(memory):
    now = datetime.now(timezone.utc)

    expired = replace(
        memory,
        expires_at=now - timedelta(seconds=1),
    )

    assert expired.is_expired(now) is True
    assert expired.is_available(now) is False


def test_future_expiration(memory):
    now = datetime.now(timezone.utc)

    future = replace(
        memory,
        expires_at=now + timedelta(days=1),
    )

    assert future.is_expired(now) is False
    assert future.is_available(now) is True


def test_exact_expiration_boundary(memory):
    now = datetime.now(timezone.utc)

    expiring = replace(memory, expires_at=now)

    assert expiring.is_expired(now) is True


def test_inactive_memory(memory):
    inactive = replace(memory, is_active=False)

    assert inactive.is_available() is False


def test_expiration_rejects_naive_current_time(memory):
    expiring = replace(
        memory,
        expires_at=datetime.now(timezone.utc),
    )

    with pytest.raises(ValueError):
        expiring.is_expired(datetime.now())


# ==========================================
# InMemoryMemoryStore tests
# ==========================================


def test_insert_and_get(store, memory):
    store.upsert(memory)

    assert store.get(
        memory.user_id,
        memory.memory_id,
    ) == memory


def test_get_missing_memory(store):
    assert store.get("user_1", "missing") is None


def test_upsert_existing_memory(store, memory):
    store.upsert(memory)

    updated = replace(
        memory,
        content="TypeScript",
        updated_at=memory.updated_at + timedelta(seconds=1),
    )

    store.upsert(updated)

    assert store.count("user_1") == 1

    assert store.get(
        memory.user_id,
        memory.memory_id,
    ) == updated


def test_list_memories(store, memory):
    store.upsert(memory)

    assert store.list_memories("user_1") == [memory]


def test_filter_by_memory_type(store, memory):
    episodic = replace(
        memory,
        memory_id="episodic_1",
        memory_type=MemoryType.EPISODIC,
        content="Completed Module 6",
    )

    store.upsert(memory)
    store.upsert(episodic)

    result = store.list_memories(
        "user_1",
        memory_type=MemoryType.SEMANTIC,
    )

    assert result == [memory]


def test_inactive_memories_excluded(store, memory):
    store.upsert(
        replace(memory, is_active=False)
    )

    assert store.list_memories("user_1") == []


def test_expired_memories_excluded(store, memory):
    store.upsert(
        replace(
            memory,
            expires_at=(
                datetime.now(timezone.utc)
                - timedelta(days=1)
            ),
        )
    )

    assert store.list_memories("user_1") == []


def test_include_inactive_memories(store, memory):
    inactive = replace(memory, is_active=False)

    store.upsert(inactive)

    assert store.list_memories(
        "user_1",
        active_only=False,
    ) == [inactive]


def test_include_expired_memories(store, memory):
    expired = replace(
        memory,
        expires_at=(
            datetime.now(timezone.utc)
            - timedelta(days=1)
        ),
    )

    store.upsert(expired)

    assert store.list_memories(
        "user_1",
        active_only=False,
    ) == [expired]


def test_get_inactive_memory(store, memory):
    inactive = replace(memory, is_active=False)

    store.upsert(inactive)

    assert store.get(
        memory.user_id,
        memory.memory_id,
    ) == inactive


def test_memories_sorted_by_updated_at(store, memory):
    newer = replace(
        memory,
        memory_id="newer_memory",
        updated_at=memory.updated_at + timedelta(seconds=1),
    )

    store.upsert(memory)
    store.upsert(newer)

    assert store.list_memories("user_1") == [
        newer,
        memory,
    ]


def test_delete_memory(store, memory):
    store.upsert(memory)

    assert store.delete(
        memory.user_id,
        memory.memory_id,
    ) is True

    assert store.get(
        memory.user_id,
        memory.memory_id,
    ) is None


def test_delete_missing_memory(store):
    assert store.delete("user_1", "missing") is False


def test_count_memories(store, memory):
    store.upsert(memory)

    assert store.count("user_1") == 1


def test_count_inactive_memories(store, memory):
    store.upsert(
        replace(memory, is_active=False)
    )

    assert store.count("user_1") == 0

    assert store.count(
        "user_1",
        active_only=False,
    ) == 1


def test_empty_store(store):
    assert store.count("user_1") == 0
    assert store.list_memories("user_1") == []


# ==========================================
# User isolation tests
# ==========================================


def test_user_isolation_get(store, memory):
    store.upsert(memory)

    assert store.get(
        "user_2",
        memory.memory_id,
    ) is None


def test_user_isolation_list(store, memory):
    store.upsert(memory)

    assert store.list_memories("user_2") == []


def test_user_isolation_delete(store, memory):
    store.upsert(memory)

    assert store.delete(
        "user_2",
        memory.memory_id,
    ) is False

    assert store.count("user_1") == 1


def test_user_isolation_count(store, memory):
    store.upsert(memory)

    assert store.count("user_2") == 0


def test_same_memory_id_different_users(store, memory):
    another = replace(
        memory,
        user_id="user_2",
        content="Java",
    )

    store.upsert(memory)
    store.upsert(another)

    assert store.get(
        "user_1",
        memory.memory_id,
    ).content == "Python"

    assert store.get(
        "user_2",
        memory.memory_id,
    ).content == "Java"

    assert store.count("user_1") == 1
    assert store.count("user_2") == 1