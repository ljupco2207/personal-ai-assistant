
from dataclasses import replace
from datetime import datetime, timezone

from personal_ai_assistant.memory.memory_candidate import (
    MemoryCandidate,
)
from personal_ai_assistant.memory.memory_record import (
    MemoryRecord,
)
from personal_ai_assistant.memory.memory_operation import (
    MemoryOperation,
)
from personal_ai_assistant.memory.memory_lifecycle_result import (
    MemoryLifecycleResult,
)
from personal_ai_assistant.memory.memory_lifecycle_policy import (
    MemoryLifecyclePolicy,
)
from personal_ai_assistant.memory.transactional_memory_store import (
    TransactionalMemoryStore,
)


class MemoryLifecycleService:

    def __init__(
        self,
        store: TransactionalMemoryStore,
        policy: MemoryLifecyclePolicy | None = None,
    ) -> None:

        self.store = store

        self.policy = (
            policy
            if policy is not None
            else MemoryLifecyclePolicy()
        )

    def apply_candidate(
        self,
        user_id: str,
        conversation_id: str,
        candidate: MemoryCandidate,
    ) -> MemoryLifecycleResult:

        if not user_id.strip():
            raise ValueError(
                "user_id must not be empty"
            )

        if not conversation_id.strip():
            raise ValueError(
                "conversation_id must not be empty"
            )

        def mutation(
            existing_memories: list[MemoryRecord],
        ) -> tuple[
            list[MemoryRecord],
            MemoryLifecycleResult,
        ]:

            now = datetime.now(timezone.utc)

            matching_memories = [
                memory
                for memory in existing_memories
                if memory.user_id == user_id
                and memory.memory_type
                == candidate.memory_type
                and memory.key == candidate.key
                and memory.is_available(now)
            ]

            return self._resolve_candidate(
                user_id=user_id,
                conversation_id=conversation_id,
                candidate=candidate,
                matching_memories=matching_memories,
                now=now,
            )

        return self.store.mutate_memories(
            user_id=user_id,
            mutation=mutation,
        )

    def _resolve_candidate(
        self,
        user_id: str,
        conversation_id: str,
        candidate: MemoryCandidate,
        matching_memories: list[MemoryRecord],
        now: datetime,
    ) -> tuple[
        list[MemoryRecord],
        MemoryLifecycleResult,
    ]:

        duplicates = [
            memory
            for memory in matching_memories
            if self.policy.is_duplicate(
                memory.content,
                candidate.content,
            )
        ]

        if duplicates:
            return self._resolve_duplicate(
                existing=duplicates[0],
                candidate=candidate,
                conversation_id=conversation_id,
                now=now,
            )

        if (
            matching_memories
            and self.policy.is_single_valued(
                candidate.memory_type,
                candidate.key,
            )
        ):

            if not self.policy.can_supersede(
                candidate.confidence
            ):
                return [], MemoryLifecycleResult(
                    operation=MemoryOperation.NOOP,
                    memory=matching_memories[0],
                    reason="Insufficient conflict confidence",
                )

            new_memory = self._create_memory(
                user_id=user_id,
                conversation_id=conversation_id,
                candidate=candidate,
                now=now,
            )

            deactivated_memories = [
                replace(
                    memory,
                    is_active=False,
                    updated_at=max(
                        now,
                        memory.updated_at,
                    ),
                )
                for memory in matching_memories
            ]

            return (
                deactivated_memories + [new_memory],
                MemoryLifecycleResult(
                    operation=MemoryOperation.SUPERSEDE,
                    memory=new_memory,
                    reason="Current fact changed",
                    superseded_memory_ids=tuple(
                        memory.memory_id
                        for memory in matching_memories
                    ),
                ),
            )

        new_memory = self._create_memory(
            user_id=user_id,
            conversation_id=conversation_id,
            candidate=candidate,
            now=now,
        )

        return [new_memory], MemoryLifecycleResult(
            operation=MemoryOperation.ADD,
            memory=new_memory,
            reason="New memory",
        )

    def _resolve_duplicate(
        self,
        existing: MemoryRecord,
        candidate: MemoryCandidate,
        conversation_id: str,
        now: datetime,
    ) -> tuple[
        list[MemoryRecord],
        MemoryLifecycleResult,
    ]:

        importance = max(
            existing.importance,
            candidate.importance,
        )

        confidence = max(
            existing.confidence,
            candidate.confidence,
        )

        if (
            importance == existing.importance
            and confidence == existing.confidence
        ):
            return [], MemoryLifecycleResult(
                operation=MemoryOperation.NOOP,
                memory=existing,
                reason="Duplicate memory",
            )

        updated_memory = replace(
            existing,
            importance=importance,
            confidence=confidence,
            updated_at=max(
                now,
                existing.updated_at,
            ),
            source_conversation_id=conversation_id,
        )

        return [updated_memory], MemoryLifecycleResult(
            operation=MemoryOperation.UPDATE,
            memory=updated_memory,
            reason="Stronger memory evidence",
        )

    def _create_memory(
        self,
        user_id: str,
        conversation_id: str,
        candidate: MemoryCandidate,
        now: datetime,
    ) -> MemoryRecord:

        return MemoryRecord(
            user_id=user_id,
            memory_type=candidate.memory_type,
            key=candidate.key,
            content=candidate.content,
            importance=candidate.importance,
            confidence=candidate.confidence,
            created_at=now,
            updated_at=now,
            expires_at=self.policy.calculate_expiration(
                memory_type=candidate.memory_type,
                now=now,
            ),
            source_conversation_id=conversation_id,
            is_active=True,
        )

    def deactivate(
        self,
        user_id: str,
        memory_id: str,
    ) -> MemoryLifecycleResult:

        def mutation(
            existing_memories: list[MemoryRecord],
        ) -> tuple[
            list[MemoryRecord],
            MemoryLifecycleResult,
        ]:

            memory = next(
                (
                    memory
                    for memory in existing_memories
                    if memory.user_id == user_id
                    and memory.memory_id == memory_id
                ),
                None,
            )

            if memory is None:
                return [], MemoryLifecycleResult(
                    operation=MemoryOperation.NOOP,
                    memory=None,
                    reason="Memory not found",
                )

            if not memory.is_active:
                return [], MemoryLifecycleResult(
                    operation=MemoryOperation.NOOP,
                    memory=memory,
                    reason="Memory already inactive",
                )

            updated_memory = replace(
                memory,
                is_active=False,
                updated_at=max(
                    datetime.now(timezone.utc),
                    memory.updated_at,
                ),
            )

            return [updated_memory], MemoryLifecycleResult(
                operation=MemoryOperation.DEACTIVATE,
                memory=updated_memory,
                reason="Memory deactivated",
            )

        return self.store.mutate_memories(
            user_id=user_id,
            mutation=mutation,
        )

    def delete(
        self,
        user_id: str,
        memory_id: str,
    ) -> MemoryLifecycleResult:

        if not user_id.strip():
            raise ValueError(
                "user_id must not be empty"
            )

        deleted = self.store.delete(
            user_id=user_id,
            memory_id=memory_id,
        )

        return MemoryLifecycleResult(
            operation=(
                MemoryOperation.DELETE
                if deleted
                else MemoryOperation.NOOP
            ),
            memory=None,
            reason=(
                "Memory deleted"
                if deleted
                else "Memory not found"
            ),
        )

    def expire_memories(
        self,
        user_id: str,
    ) -> int:

        def mutation(
            existing_memories: list[MemoryRecord],
        ) -> tuple[list[MemoryRecord], int]:

            now = datetime.now(timezone.utc)

            expired_memories = [
                replace(
                    memory,
                    is_active=False,
                    updated_at=max(
                        now,
                        memory.updated_at,
                    ),
                )
                for memory in existing_memories
                if memory.user_id == user_id
                and memory.is_active
                and memory.is_expired(now)
            ]

            return (
                expired_memories,
                len(expired_memories),
            )

        return self.store.mutate_memories(
            user_id=user_id,
            mutation=mutation,
        )
