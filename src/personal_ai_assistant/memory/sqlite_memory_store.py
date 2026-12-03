
import sqlite3

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import TypeVar

from personal_ai_assistant.memory.memory_record import (
    MemoryRecord,
)
from personal_ai_assistant.memory.memory_type import (
    MemoryType,
)


T = TypeVar("T")


class SQLiteMemoryStore:

    def __init__(
        self,
        path: Path,
    ) -> None:

        self.path = path

        self.path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self._initialize_database()

    @contextmanager
    def _connect(
        self,
    ) -> Iterator[sqlite3.Connection]:

        connection = sqlite3.connect(
            self.path,
            timeout=5.0,
        )

        connection.row_factory = sqlite3.Row

        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _initialize_database(self) -> None:

        with self._connect() as connection:

            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    user_id TEXT NOT NULL,
                    memory_id TEXT NOT NULL,
                    memory_type TEXT NOT NULL,
                    key TEXT NOT NULL,
                    content TEXT NOT NULL,

                    importance REAL NOT NULL
                        CHECK (
                            importance >= 0
                            AND importance <= 1
                        ),

                    confidence REAL NOT NULL
                        CHECK (
                            confidence >= 0
                            AND confidence <= 1
                        ),

                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    expires_at TEXT,
                    source_conversation_id TEXT,

                    is_active INTEGER NOT NULL
                        CHECK (is_active IN (0, 1)),

                    PRIMARY KEY (user_id, memory_id)
                )
                """
            )

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS
                    idx_memories_user_type
                ON memories (
                    user_id,
                    memory_type,
                    is_active
                )
                """
            )

    # -----------------------------------------------------
    # Insert and update
    # -----------------------------------------------------

    def upsert(
        self,
        memory: MemoryRecord,
    ) -> None:

        with self._connect() as connection:

            self._upsert_with_connection(
                connection,
                memory,
            )

    def _upsert_with_connection(
        self,
        connection: sqlite3.Connection,
        memory: MemoryRecord,
    ) -> None:

        connection.execute(
            """
            INSERT INTO memories (
                user_id,
                memory_id,
                memory_type,
                key,
                content,
                importance,
                confidence,
                created_at,
                updated_at,
                expires_at,
                source_conversation_id,
                is_active
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)

            ON CONFLICT(user_id, memory_id)
            DO UPDATE SET
                memory_type = excluded.memory_type,
                key = excluded.key,
                content = excluded.content,
                importance = excluded.importance,
                confidence = excluded.confidence,
                updated_at = excluded.updated_at,
                expires_at = excluded.expires_at,
                source_conversation_id =
                    excluded.source_conversation_id,
                is_active = excluded.is_active
            """,
            (
                memory.user_id,
                memory.memory_id,
                memory.memory_type.value,
                memory.key,
                memory.content,
                memory.importance,
                memory.confidence,
                self._serialize_datetime(
                    memory.created_at
                ),
                self._serialize_datetime(
                    memory.updated_at
                ),
                self._serialize_datetime(
                    memory.expires_at
                ),
                memory.source_conversation_id,
                int(memory.is_active),
            ),
        )

    # -----------------------------------------------------
    # Atomic memory mutations
    # -----------------------------------------------------

    def mutate_memories(
        self,
        user_id: str,
        mutation: Callable[
            [list[MemoryRecord]],
            tuple[list[MemoryRecord], T],
        ],
    ) -> T:

        if not user_id.strip():
            raise ValueError(
                "user_id must not be empty"
            )

        with self._connect() as connection:

            connection.execute(
                "BEGIN IMMEDIATE"
            )

            rows = connection.execute(
                """
                SELECT *
                FROM memories
                WHERE user_id = ?
                ORDER BY
                    updated_at DESC,
                    memory_id ASC
                """,
                (user_id,),
            ).fetchall()

            existing_memories = [
                self._to_record(row)
                for row in rows
            ]

            changes, result = mutation(
                existing_memories
            )

            for memory in changes:

                if memory.user_id != user_id:
                    raise PermissionError(
                        "Cross-user memory mutation"
                    )

                self._upsert_with_connection(
                    connection,
                    memory,
                )

            return result

    # -----------------------------------------------------
    # Retrieve a single memory
    # -----------------------------------------------------

    def get(
        self,
        user_id: str,
        memory_id: str,
    ) -> MemoryRecord | None:

        with self._connect() as connection:

            row = connection.execute(
                """
                SELECT *
                FROM memories
                WHERE user_id = ?
                  AND memory_id = ?
                """,
                (
                    user_id,
                    memory_id,
                ),
            ).fetchone()

        if row is None:
            return None

        return self._to_record(row)

    # -----------------------------------------------------
    # List memories
    # -----------------------------------------------------

    def list_memories(
        self,
        user_id: str,
        memory_type: MemoryType | None = None,
        active_only: bool = True,
    ) -> list[MemoryRecord]:

        query = """
            SELECT *
            FROM memories
            WHERE user_id = ?
        """

        parameters: list[str] = [
            user_id
        ]

        if memory_type is not None:

            query += """
                AND memory_type = ?
            """

            parameters.append(
                memory_type.value
            )

        if active_only:

            query += """
                AND is_active = 1
                AND (
                    expires_at IS NULL
                    OR expires_at > ?
                )
            """

            parameters.append(
                datetime.now(
                    timezone.utc
                ).isoformat()
            )

        query += """
            ORDER BY
                updated_at DESC,
                memory_id ASC
        """

        with self._connect() as connection:

            rows = connection.execute(
                query,
                parameters,
            ).fetchall()

        return [
            self._to_record(row)
            for row in rows
        ]

    # -----------------------------------------------------
    # Delete memory
    # -----------------------------------------------------

    def delete(
        self,
        user_id: str,
        memory_id: str,
    ) -> bool:

        with self._connect() as connection:

            cursor = connection.execute(
                """
                DELETE FROM memories
                WHERE user_id = ?
                  AND memory_id = ?
                """,
                (
                    user_id,
                    memory_id,
                ),
            )

            return cursor.rowcount > 0

    # -----------------------------------------------------
    # Count memories
    # -----------------------------------------------------

    def count(
        self,
        user_id: str,
        memory_type: MemoryType | None = None,
        active_only: bool = True,
    ) -> int:

        return len(
            self.list_memories(
                user_id=user_id,
                memory_type=memory_type,
                active_only=active_only,
            )
        )

    # -----------------------------------------------------
    # Serialization
    # -----------------------------------------------------

    @staticmethod
    def _serialize_datetime(
        value: datetime | None,
    ) -> str | None:

        if value is None:
            return None

        return value.astimezone(
            timezone.utc
        ).isoformat()

    # -----------------------------------------------------
    # Database row conversion
    # -----------------------------------------------------

    @staticmethod
    def _to_record(
        row: sqlite3.Row,
    ) -> MemoryRecord:

        return MemoryRecord(
            user_id=row["user_id"],
            memory_id=row["memory_id"],
            memory_type=MemoryType(
                row["memory_type"]
            ),
            key=row["key"],
            content=row["content"],
            importance=row["importance"],
            confidence=row["confidence"],
            created_at=datetime.fromisoformat(
                row["created_at"]
            ),
            updated_at=datetime.fromisoformat(
                row["updated_at"]
            ),
            expires_at=(
                datetime.fromisoformat(
                    row["expires_at"]
                )
                if row["expires_at"] is not None
                else None
            ),
            source_conversation_id=(
                row["source_conversation_id"]
            ),
            is_active=bool(
                row["is_active"]
            ),
        )
