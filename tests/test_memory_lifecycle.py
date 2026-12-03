
import asyncio

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from threading import Barrier
from unittest.mock import AsyncMock

import pytest

from personal_ai_assistant.memory.memory_candidate import (
    MemoryCandidate,
)
from personal_ai_assistant.memory.memory_candidate_filter import (
    MemoryCandidateFilter,
)
from personal_ai_assistant.memory.memory_extraction_service import (
    MemoryExtractionService,
)
from personal_ai_assistant.memory.memory_lifecycle_policy import (
    MemoryLifecyclePolicy,
)
from personal_ai_assistant.memory.memory_lifecycle_service import (
    MemoryLifecycleService,
)
from personal_ai_assistant.memory.memory_operation import (
    MemoryOperation,
)
from personal_ai_assistant.memory.memory_record import (
    MemoryRecord,
)
from personal_ai_assistant.memory.memory_type import (
    MemoryType,
)
from personal_ai_assistant.memory.sqlite_memory_store import (
    SQLiteMemoryStore,
)


# ---------------------------------------------------------
# Helpers and fixtures
# ---------------------------------------------------------


def make_candidate(**overrides):
    data = {
        "memory_type": MemoryType.SEMANTIC,
        "key": "current_profession",
        "content": "User is an iOS developer",
        "evidence": "I am an iOS developer",
        "importance": 0.9,
        "confidence": 1.0,
    }

    data.update(overrides)

    return MemoryCandidate(**data)


def make_memory(**overrides):
    data = {
        "user_id": "user_1",
        "memory_type": MemoryType.SEMANTIC,
        "key": "current_profession",
        "content": "User is an iOS developer",
        "importance": 0.9,
        "confidence": 1.0,
    }

    data.update(overrides)

    return MemoryRecord(**data)


@pytest.fixture
def store(tmp_path):
    return SQLiteMemoryStore(
        path=tmp_path / "assistant.db",
    )


@pytest.fixture
def policy():
    return MemoryLifecyclePolicy()


@pytest.fixture
def service(store, policy):
    return MemoryLifecycleService(
        store=store,
        policy=policy,
    )


def apply(
    service,
    candidate=None,
    user_id="user_1",
    conversation_id="conversation_1",
):
    return service.apply_candidate(
        user_id=user_id,
        conversation_id=conversation_id,
        candidate=(
            candidate
            if candidate is not None
            else make_candidate()
        ),
    )


# ---------------------------------------------------------
# 1. Lifecycle policy
# ---------------------------------------------------------


def test_default_policy(policy):
    assert policy.min_conflict_confidence == 0.9
    assert policy.episodic_ttl_days is None


@pytest.mark.parametrize(
    "confidence",
    [-0.1, 1.1, float("nan")],
)
def test_invalid_conflict_confidence(confidence):
    with pytest.raises(ValueError):
        MemoryLifecyclePolicy(
            min_conflict_confidence=confidence,
        )


@pytest.mark.parametrize(
    "ttl",
    [0, -1, True, 1.5],
)
def test_invalid_episodic_ttl(ttl):
    with pytest.raises(ValueError):
        MemoryLifecyclePolicy(
            episodic_ttl_days=ttl,
        )


def test_single_valued_semantic_key(policy):
    assert policy.is_single_valued(
        MemoryType.SEMANTIC,
        "current_profession",
    )


def test_unknown_key_is_multi_valued(policy):
    assert not policy.is_single_valued(
        MemoryType.SEMANTIC,
        "favorite_movies",
    )


def test_episodic_memory_is_multi_valued(policy):
    assert not policy.is_single_valued(
        MemoryType.EPISODIC,
        "current_profession",
    )


@pytest.mark.parametrize(
    "first, second",
    [
        ("Swift", "SWIFT"),
        ("User prefers Swift", "User  prefers Swift"),
        (" Swift ", "swift"),
        ("Ｓｗｉｆｔ", "Swift"),
    ],
)
def test_content_normalization(
    policy,
    first,
    second,
):
    assert policy.is_duplicate(first, second)


def test_different_content_is_not_duplicate(policy):
    assert not policy.is_duplicate(
        "Prefers Swift",
        "Prefers Python",
    )


@pytest.mark.parametrize(
    "confidence, expected",
    [
        (0.8, False),
        (0.89, False),
        (0.9, True),
        (1.0, True),
    ],
)
def test_conflict_threshold(
    policy,
    confidence,
    expected,
):
    assert (
        policy.can_supersede(confidence)
        is expected
    )


def test_default_memory_has_no_expiration(policy):
    now = datetime.now(timezone.utc)

    for memory_type in MemoryType:
        assert policy.calculate_expiration(
            memory_type,
            now,
        ) is None


def test_configurable_episodic_expiration():
    policy = MemoryLifecyclePolicy(
        episodic_ttl_days=30,
    )

    now = datetime.now(timezone.utc)

    assert policy.calculate_expiration(
        MemoryType.EPISODIC,
        now,
    ) == now + timedelta(days=30)

    assert policy.calculate_expiration(
        MemoryType.SEMANTIC,
        now,
    ) is None


# ---------------------------------------------------------
# 2. Adding and deduplicating memories
# ---------------------------------------------------------


def test_add_new_memory(service, store):
    result = apply(service)

    assert result.operation == MemoryOperation.ADD
    assert result.changed is True
    assert result.memory is not None

    assert store.count("user_1") == 1

    assert store.get(
        "user_1",
        result.memory.memory_id,
    ) == result.memory


def test_exact_duplicate_is_noop(service, store):
    first = apply(service)
    second = apply(service)

    assert second.operation == MemoryOperation.NOOP
    assert second.changed is False
    assert second.memory == first.memory

    assert store.count(
        "user_1",
        active_only=False,
    ) == 1


def test_normalized_duplicate_is_noop(
    service,
    store,
):
    first = apply(service)

    second = apply(
        service,
        make_candidate(
            content="USER  IS AN IOS DEVELOPER",
        ),
    )

    assert second.operation == MemoryOperation.NOOP
    assert second.memory == first.memory
    assert store.count("user_1") == 1


def test_duplicate_persists_across_restart(
    service,
    store,
):
    first = apply(service)

    restarted_store = SQLiteMemoryStore(
        path=store.path,
    )

    restarted_service = MemoryLifecycleService(
        store=restarted_store,
    )

    second = apply(restarted_service)

    assert second.operation == MemoryOperation.NOOP
    assert second.memory == first.memory


def test_duplicate_updates_stronger_evidence(
    service,
    store,
):
    first = apply(
        service,
        make_candidate(
            confidence=0.8,
            importance=0.7,
        ),
    )

    second = apply(
        service,
        make_candidate(
            confidence=1.0,
            importance=0.95,
        ),
        conversation_id="conversation_2",
    )

    assert second.operation == MemoryOperation.UPDATE

    assert (
        second.memory.memory_id
        == first.memory.memory_id
    )

    assert (
        second.memory.created_at
        == first.memory.created_at
    )

    assert second.memory.confidence == 1.0
    assert second.memory.importance == 0.95

    assert (
        second.memory.source_conversation_id
        == "conversation_2"
    )

    assert store.count("user_1") == 1


def test_duplicate_does_not_reduce_confidence(
    service,
):
    first = apply(service)

    second = apply(
        service,
        make_candidate(
            confidence=0.8,
            importance=0.7,
        ),
    )

    assert second.operation == MemoryOperation.NOOP
    assert second.memory == first.memory


# ---------------------------------------------------------
# 3. Conflict resolution
# ---------------------------------------------------------


def test_supersede_current_profession(
    service,
    store,
):
    first = apply(service)

    second = apply(
        service,
        make_candidate(
            content="User is an AI engineer",
        ),
    )

    assert (
        second.operation
        == MemoryOperation.SUPERSEDE
    )

    assert second.superseded_memory_ids == (
        first.memory.memory_id,
    )

    old_memory = store.get(
        "user_1",
        first.memory.memory_id,
    )

    assert old_memory.is_active is False
    assert second.memory.is_active is True

    assert store.count("user_1") == 1

    assert store.count(
        "user_1",
        active_only=False,
    ) == 2


def test_low_confidence_conflict_is_rejected(
    service,
    store,
):
    first = apply(service)

    second = apply(
        service,
        make_candidate(
            content="User is an AI engineer",
            confidence=0.85,
        ),
    )

    assert second.operation == MemoryOperation.NOOP
    assert second.memory == first.memory
    assert store.count("user_1") == 1


def test_multiple_episodic_memories(
    service,
    store,
):
    first = apply(
        service,
        make_candidate(
            memory_type=MemoryType.EPISODIC,
            key="completed_course",
            content="Completed RAG course",
        ),
    )

    second = apply(
        service,
        make_candidate(
            memory_type=MemoryType.EPISODIC,
            key="completed_course",
            content="Completed Python course",
        ),
    )

    assert first.operation == MemoryOperation.ADD
    assert second.operation == MemoryOperation.ADD
    assert store.count("user_1") == 2


def test_multiple_values_for_unknown_key(
    service,
    store,
):
    for movie in ("Interstellar", "Inception"):
        result = apply(
            service,
            make_candidate(
                key="favorite_movies",
                content=movie,
            ),
        )

        assert result.operation == MemoryOperation.ADD

    assert store.count("user_1") == 2


def test_procedural_memory_can_be_superseded(
    service,
    store,
):
    first = apply(
        service,
        make_candidate(
            memory_type=MemoryType.PROCEDURAL,
            key="preferred_response_style",
            content="Detailed responses",
        ),
    )

    second = apply(
        service,
        make_candidate(
            memory_type=MemoryType.PROCEDURAL,
            key="preferred_response_style",
            content="Concise responses",
        ),
    )

    assert (
        second.operation
        == MemoryOperation.SUPERSEDE
    )

    assert not store.get(
        "user_1",
        first.memory.memory_id,
    ).is_active


def test_supersedes_multiple_conflicting_records(
    service,
    store,
):
    first = make_memory(
        content="iOS developer",
    )

    second = make_memory(
        content="Software developer",
    )

    store.upsert(first)
    store.upsert(second)

    result = apply(
        service,
        make_candidate(
            content="AI engineer",
        ),
    )

    assert (
        result.operation
        == MemoryOperation.SUPERSEDE
    )

    assert set(result.superseded_memory_ids) == {
        first.memory_id,
        second.memory_id,
    }

    assert store.count("user_1") == 1

    assert store.count(
        "user_1",
        active_only=False,
    ) == 3


def test_inactive_memory_does_not_block_add(
    service,
    store,
):
    store.upsert(
        make_memory(is_active=False)
    )

    result = apply(service)

    assert result.operation == MemoryOperation.ADD
    assert store.count("user_1") == 1


def test_conflict_resolution_is_user_scoped(
    service,
    store,
):
    first = apply(
        service,
        user_id="user_1",
    )

    second = apply(
        service,
        make_candidate(
            content="AI engineer",
        ),
        user_id="user_2",
    )

    assert second.operation == MemoryOperation.ADD

    assert store.get(
        "user_1",
        first.memory.memory_id,
    ).is_active

    assert store.count("user_1") == 1
    assert store.count("user_2") == 1


# ---------------------------------------------------------
# 4. Deactivation and deletion
# ---------------------------------------------------------


def test_deactivate_memory(service, store):
    first = apply(service)

    result = service.deactivate(
        user_id="user_1",
        memory_id=first.memory.memory_id,
    )

    assert (
        result.operation
        == MemoryOperation.DEACTIVATE
    )

    assert result.memory.is_active is False
    assert store.count("user_1") == 0

    assert store.count(
        "user_1",
        active_only=False,
    ) == 1


def test_deactivate_missing_memory(service):
    result = service.deactivate(
        user_id="user_1",
        memory_id="missing",
    )

    assert result.operation == MemoryOperation.NOOP
    assert result.memory is None


def test_deactivate_already_inactive_memory(
    service,
    store,
):
    memory = make_memory(is_active=False)
    store.upsert(memory)

    result = service.deactivate(
        user_id="user_1",
        memory_id=memory.memory_id,
    )

    assert result.operation == MemoryOperation.NOOP


def test_cross_user_deactivation_is_rejected(
    service,
    store,
):
    first = apply(service)

    result = service.deactivate(
        user_id="user_2",
        memory_id=first.memory.memory_id,
    )

    assert result.operation == MemoryOperation.NOOP
    assert store.count("user_1") == 1


def test_delete_memory(service, store):
    first = apply(service)

    result = service.delete(
        user_id="user_1",
        memory_id=first.memory.memory_id,
    )

    assert result.operation == MemoryOperation.DELETE
    assert result.changed is True

    assert store.get(
        "user_1",
        first.memory.memory_id,
    ) is None


def test_delete_missing_memory(service):
    result = service.delete(
        user_id="user_1",
        memory_id="missing",
    )

    assert result.operation == MemoryOperation.NOOP


def test_cross_user_deletion_is_rejected(
    service,
    store,
):
    first = apply(service)

    result = service.delete(
        user_id="user_2",
        memory_id=first.memory.memory_id,
    )

    assert result.operation == MemoryOperation.NOOP
    assert store.count("user_1") == 1


# ---------------------------------------------------------
# 5. Expiration
# ---------------------------------------------------------


def test_expire_memories(service, store):
    now = datetime.now(timezone.utc)

    expired = make_memory(
        created_at=now - timedelta(days=10),
        updated_at=now - timedelta(days=10),
        expires_at=now - timedelta(days=1),
    )

    available = make_memory(
        key="favorite_language",
        expires_at=now + timedelta(days=10),
    )

    store.upsert(expired)
    store.upsert(available)

    count = service.expire_memories("user_1")

    assert count == 1

    assert not store.get(
        "user_1",
        expired.memory_id,
    ).is_active

    assert store.get(
        "user_1",
        available.memory_id,
    ).is_active


def test_expiration_is_idempotent(service, store):
    now = datetime.now(timezone.utc)

    memory = make_memory(
        created_at=now - timedelta(days=10),
        updated_at=now - timedelta(days=10),
        expires_at=now - timedelta(days=1),
    )

    store.upsert(memory)

    assert service.expire_memories("user_1") == 1
    assert service.expire_memories("user_1") == 0


def test_expiration_is_user_scoped(service, store):
    now = datetime.now(timezone.utc)

    memory = make_memory(
        user_id="user_2",
        created_at=now - timedelta(days=10),
        updated_at=now - timedelta(days=10),
        expires_at=now - timedelta(days=1),
    )

    store.upsert(memory)

    assert service.expire_memories("user_1") == 0

    assert store.get(
        "user_2",
        memory.memory_id,
    ).is_active


def test_lifecycle_applies_episodic_ttl(store):
    service = MemoryLifecycleService(
        store=store,
        policy=MemoryLifecyclePolicy(
            episodic_ttl_days=30,
        ),
    )

    result = apply(
        service,
        make_candidate(
            memory_type=MemoryType.EPISODIC,
            key="completed_course",
        ),
    )

    assert result.memory.expires_at == (
        result.memory.created_at
        + timedelta(days=30)
    )


def test_expired_memory_does_not_block_new_memory(
    service,
    store,
):
    now = datetime.now(timezone.utc)

    store.upsert(
        make_memory(
            created_at=now - timedelta(days=10),
            updated_at=now - timedelta(days=10),
            expires_at=now - timedelta(days=1),
        )
    )

    result = apply(service)

    assert result.operation == MemoryOperation.ADD
    assert store.count("user_1") == 1


# ---------------------------------------------------------
# 6. Atomic SQLite transactions
# ---------------------------------------------------------


def test_atomic_mutation_returns_result(store):
    memory = make_memory()

    def mutation(existing):
        assert existing == []
        return [memory], "success"

    result = store.mutate_memories(
        user_id="user_1",
        mutation=mutation,
    )

    assert result == "success"
    assert store.count("user_1") == 1


def test_atomic_mutation_rolls_back_on_error(store):
    original = make_memory()
    store.upsert(original)

    deactivated = replace(
        original,
        is_active=False,
    )

    foreign_memory = make_memory(
        user_id="user_2",
    )

    def mutation(existing):
        return [
            deactivated,
            foreign_memory,
        ], None

    with pytest.raises(PermissionError):
        store.mutate_memories(
            user_id="user_1",
            mutation=mutation,
        )

    # The first write must also be rolled back.
    assert store.get(
        "user_1",
        original.memory_id,
    ) == original

    assert store.count("user_2") == 0


def test_atomic_mutation_reads_only_current_user(
    store,
):
    store.upsert(make_memory(user_id="user_1"))
    store.upsert(make_memory(user_id="user_2"))

    def mutation(existing):
        assert len(existing) == 1
        assert existing[0].user_id == "user_1"
        return [], len(existing)

    assert store.mutate_memories(
        user_id="user_1",
        mutation=mutation,
    ) == 1


def test_failed_mutation_callback_preserves_data(
    store,
):
    original = make_memory()
    store.upsert(original)

    def mutation(existing):
        raise RuntimeError("Mutation failed")

    with pytest.raises(RuntimeError):
        store.mutate_memories(
            user_id="user_1",
            mutation=mutation,
        )

    assert store.get(
        "user_1",
        original.memory_id,
    ) == original


def test_concurrent_duplicate_candidates(
    service,
    store,
):
    barrier = Barrier(5)

    def worker(index):
        barrier.wait(timeout=5)

        return apply(
            service,
            conversation_id=f"conversation_{index}",
        )

    with ThreadPoolExecutor(max_workers=5) as executor:
        results = list(
            executor.map(worker, range(5))
        )

    operations = [
        result.operation
        for result in results
    ]

    assert operations.count(MemoryOperation.ADD) == 1
    assert operations.count(MemoryOperation.NOOP) == 4

    assert store.count(
        "user_1",
        active_only=False,
    ) == 1


def test_concurrent_conflicting_candidates(
    service,
    store,
):
    apply(service)

    barrier = Barrier(3)

    def worker(index):
        barrier.wait(timeout=5)

        return apply(
            service,
            make_candidate(
                content=f"Profession {index}",
            ),
        )

    with ThreadPoolExecutor(max_workers=3) as executor:
        results = list(
            executor.map(worker, range(3))
        )

    assert all(
        result.operation == MemoryOperation.SUPERSEDE
        for result in results
    )

    assert store.count("user_1") == 1

    assert store.count(
        "user_1",
        active_only=False,
    ) == 4


# ---------------------------------------------------------
# 7. Extraction service integration
# ---------------------------------------------------------


def make_extraction_service(
    store,
    lifecycle_service,
    candidates,
):
    extractor = AsyncMock()
    extractor.extract.return_value = candidates

    return MemoryExtractionService(
        extractor=extractor,
        candidate_filter=MemoryCandidateFilter(),
        store=store,
        lifecycle_service=lifecycle_service,
    )


def test_extraction_persists_new_memory(
    service,
    store,
):
    extraction_service = make_extraction_service(
        store,
        service,
        [make_candidate()],
    )

    memories = asyncio.run(
        extraction_service.extract_and_store(
            user_id="user_1",
            conversation_id="conversation_1",
            messages=[
                {
                    "role": "user",
                    "content": "I am an iOS developer",
                },
            ],
        )
    )

    assert len(memories) == 1
    assert store.count("user_1") == 1


def test_extraction_deduplicates_across_sessions(
    service,
    store,
):
    extraction_service = make_extraction_service(
        store,
        service,
        [make_candidate()],
    )

    async def run():
        messages = [
            {
                "role": "user",
                "content": "I am an iOS developer",
            },
        ]

        first = await extraction_service.extract_and_store(
            user_id="user_1",
            conversation_id="conversation_1",
            messages=messages,
        )

        second = await extraction_service.extract_and_store(
            user_id="user_1",
            conversation_id="conversation_2",
            messages=messages,
        )

        return first, second

    first, second = asyncio.run(run())

    assert len(first) == 1
    assert second == []
    assert store.count("user_1") == 1


def test_extraction_supersedes_conflicting_memory(
    service,
    store,
):
    first = apply(service)

    candidate = make_candidate(
        content="User is an AI engineer",
        evidence="I am now an AI engineer",
    )

    extraction_service = make_extraction_service(
        store,
        service,
        [candidate],
    )

    memories = asyncio.run(
        extraction_service.extract_and_store(
            user_id="user_1",
            conversation_id="conversation_2",
            messages=[
                {
                    "role": "user",
                    "content": "I am now an AI engineer",
                },
            ],
        )
    )

    assert len(memories) == 1

    assert memories[0].content == (
        "User is an AI engineer"
    )

    assert not store.get(
        "user_1",
        first.memory.memory_id,
    ).is_active

    assert store.count("user_1") == 1


def test_extraction_filters_unsupported_candidate(
    service,
    store,
):
    extraction_service = make_extraction_service(
        store,
        service,
        [make_candidate()],
    )

    memories = asyncio.run(
        extraction_service.extract_and_store(
            user_id="user_1",
            conversation_id="conversation_1",
            messages=[
                {
                    "role": "user",
                    "content": "Hello",
                },
            ],
        )
    )

    assert memories == []
    assert store.count("user_1") == 0


def test_extraction_rejects_uncertain_conflict(
    service,
    store,
):
    first = apply(service)

    candidate = make_candidate(
        content="User is an AI engineer",
        evidence="I am now an AI engineer",
        confidence=0.85,
    )

    extraction_service = make_extraction_service(
        store,
        service,
        [candidate],
    )

    memories = asyncio.run(
        extraction_service.extract_and_store(
            user_id="user_1",
            conversation_id="conversation_2",
            messages=[
                {
                    "role": "user",
                    "content": "I am now an AI engineer",
                },
            ],
        )
    )

    assert memories == []

    assert store.get(
        "user_1",
        first.memory.memory_id,
    ).is_active

    assert store.count("user_1") == 1
