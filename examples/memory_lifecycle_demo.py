
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from personal_ai_assistant.memory.memory_candidate import (
    MemoryCandidate,
)
from personal_ai_assistant.memory.memory_lifecycle_service import (
    MemoryLifecycleService,
)
from personal_ai_assistant.memory.memory_lifecycle_result import (
    MemoryLifecycleResult,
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


USER_ID = "demo_user"


def make_candidate(
    content: str,
    confidence: float = 1.0,
    importance: float = 0.9,
    key: str = "current_profession",
    memory_type: MemoryType = MemoryType.SEMANTIC,
) -> MemoryCandidate:

    return MemoryCandidate(
        memory_type=memory_type,
        key=key,
        content=content,
        evidence=content,
        confidence=confidence,
        importance=importance,
    )


def print_result(
    title: str,
    result: MemoryLifecycleResult,
) -> None:

    print("\n" + "=" * 65)
    print(title)
    print(f"Operation: {result.operation.value.upper()}")
    print(f"Reason: {result.reason}")
    print(f"Changed: {result.changed}")

    if result.memory is not None:
        memory = result.memory

        print(f"Memory ID: {memory.memory_id}")
        print(f"Content: {memory.content}")
        print(f"Active: {memory.is_active}")
        print(f"Confidence: {memory.confidence}")
        print(f"Importance: {memory.importance}")

    if result.superseded_memory_ids:
        print(
            "Superseded IDs:",
            result.superseded_memory_ids,
        )


def print_memories(
    store: SQLiteMemoryStore,
) -> None:

    memories = store.list_memories(
        user_id=USER_ID,
        active_only=False,
    )

    print("\n" + "-" * 65)
    print("DATABASE STATE")

    for memory in memories:

        status = (
            "ACTIVE"
            if memory.is_available()
            else "INACTIVE"
        )

        print(
            f"[{status}] "
            f"{memory.key}: "
            f"{memory.content}"
        )

    print(
        f"\nActive memories: "
        f"{store.count(USER_ID)}"
    )

    print(
        f"Total memories: "
        f"{store.count(USER_ID, active_only=False)}"
    )


def run_demo(path: Path) -> None:

    store = SQLiteMemoryStore(path=path)

    service = MemoryLifecycleService(
        store=store,
    )

    # 1. ADD

    first = service.apply_candidate(
        user_id=USER_ID,
        conversation_id="conversation_1",
        candidate=make_candidate(
            content="User is an iOS developer",
            confidence=0.85,
            importance=0.8,
        ),
    )

    print_result("1. ADD", first)

    # 2. NOOP

    duplicate = service.apply_candidate(
        user_id=USER_ID,
        conversation_id="conversation_2",
        candidate=make_candidate(
            content="USER IS AN IOS DEVELOPER",
            confidence=0.85,
            importance=0.8,
        ),
    )

    print_result("2. DUPLICATE", duplicate)

    # 3. UPDATE

    updated = service.apply_candidate(
        user_id=USER_ID,
        conversation_id="conversation_3",
        candidate=make_candidate(
            content="User is an iOS developer",
            confidence=1.0,
            importance=0.95,
        ),
    )

    print_result("3. UPDATE", updated)

    # 4. Reject uncertain conflict

    uncertain = service.apply_candidate(
        user_id=USER_ID,
        conversation_id="conversation_4",
        candidate=make_candidate(
            content="User is an AI engineer",
            confidence=0.85,
        ),
    )

    print_result(
        "4. UNCERTAIN CONFLICT",
        uncertain,
    )

    # 5. SUPERSEDE

    superseded = service.apply_candidate(
        user_id=USER_ID,
        conversation_id="conversation_5",
        candidate=make_candidate(
            content="User is an AI engineer",
            confidence=1.0,
        ),
    )

    print_result("5. SUPERSEDE", superseded)

    # 6. Multiple episodic memories

    rag_course = service.apply_candidate(
        user_id=USER_ID,
        conversation_id="conversation_6",
        candidate=make_candidate(
            content="User completed a RAG course",
            key="completed_course",
            memory_type=MemoryType.EPISODIC,
        ),
    )

    python_course = service.apply_candidate(
        user_id=USER_ID,
        conversation_id="conversation_7",
        candidate=make_candidate(
            content="User completed a Python course",
            key="completed_course",
            memory_type=MemoryType.EPISODIC,
        ),
    )

    print_result("6A. ADD RAG COURSE", rag_course)
    print_result("6B. ADD PYTHON COURSE", python_course)

    print_memories(store)

    # 7. DEACTIVATE

    assert rag_course.memory is not None

    deactivated = service.deactivate(
        user_id=USER_ID,
        memory_id=rag_course.memory.memory_id,
    )

    print_result("7. DEACTIVATE", deactivated)

    # 8. DELETE

    assert python_course.memory is not None

    deleted = service.delete(
        user_id=USER_ID,
        memory_id=python_course.memory.memory_id,
    )

    print_result("8. DELETE", deleted)

    # 9. EXPIRATION

    now = datetime.now(timezone.utc)

    expired_memory = MemoryRecord(
        user_id=USER_ID,
        memory_type=MemoryType.EPISODIC,
        key="temporary_event",
        content="Temporary interview preparation",
        created_at=now - timedelta(days=10),
        updated_at=now - timedelta(days=10),
        expires_at=now - timedelta(days=1),
    )

    store.upsert(expired_memory)

    print("\n" + "=" * 65)
    print("9. EXPIRATION")

    print(
        "Expired memory available:",
        expired_memory.is_available(),
    )

    print(
        "Expired memories processed:",
        service.expire_memories(USER_ID),
    )

    print(
        "Second expiration run:",
        service.expire_memories(USER_ID),
    )

    # 10. Persistence across restart

    restarted_store = SQLiteMemoryStore(
        path=path,
    )

    print("\n" + "=" * 65)
    print("10. RESTART VERIFICATION")

    print_memories(restarted_store)

    assert restarted_store.count(USER_ID) == 1

    assert restarted_store.count(
        USER_ID,
        active_only=False,
    ) == 4

    active_memories = restarted_store.list_memories(
        user_id=USER_ID,
    )

    assert active_memories[0].content == (
        "User is an AI engineer"
    )

    print("\nMemory lifecycle demo completed successfully.")


def main() -> None:

    with TemporaryDirectory() as directory:

        path = Path(directory) / "lifecycle_demo.db"

        run_demo(path)


if __name__ == "__main__":
    main()
