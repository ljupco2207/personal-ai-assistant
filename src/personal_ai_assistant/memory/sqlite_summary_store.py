
import sqlite3

from collections.abc import Generator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from personal_ai_assistant.memory.conversation_summary import (
    ConversationSummary,
)


class SummaryConflictError(Exception):
    """Summary update conflicts with stored state."""


class SQLiteSummaryStore:

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self._initialize()

    @contextmanager
    def _connect(
        self,
    ) -> Generator[sqlite3.Connection, None, None]:

        connection = sqlite3.connect(
            self.path,
            timeout=5.0,
        )

        connection.row_factory = sqlite3.Row

        connection.execute(
            "PRAGMA foreign_keys = ON"
        )

        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _initialize(self) -> None:

        with self._connect() as connection:

            connection.execute("""
                CREATE TABLE IF NOT EXISTS
                conversation_summaries (
                    conversation_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    content TEXT NOT NULL,
                    summarized_message_count
                        INTEGER NOT NULL CHECK (
                            summarized_message_count > 0
                        ),
                    version INTEGER NOT NULL CHECK (
                        version > 0
                    ),
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,

                    FOREIGN KEY (conversation_id)
                        REFERENCES conversations (
                            conversation_id
                        )
                        ON DELETE CASCADE
                )
            """)

            connection.execute("""
                CREATE INDEX IF NOT EXISTS
                idx_summaries_user
                ON conversation_summaries(user_id)
            """)

    def save(
        self,
        summary: ConversationSummary,
    ) -> None:

        with self._connect() as connection:

            # Serialize competing writes.
            connection.execute("BEGIN IMMEDIATE")

            owner = connection.execute("""
                SELECT user_id
                FROM conversations
                WHERE conversation_id = ?
            """, (
                summary.conversation_id,
            )).fetchone()

            if (
                owner is None
                or owner["user_id"] != summary.user_id
            ):
                raise PermissionError(
                    "Conversation unavailable"
                )

            message_count = connection.execute("""
                SELECT COUNT(*) AS total
                FROM conversation_messages
                WHERE conversation_id = ?
            """, (
                summary.conversation_id,
            )).fetchone()["total"]

            if (
                summary.summarized_message_count
                > message_count
            ):
                raise ValueError(
                    "Summary coverage exceeds "
                    "stored conversation history"
                )

            existing = connection.execute("""
                SELECT *
                FROM conversation_summaries
                WHERE conversation_id = ?
            """, (
                summary.conversation_id,
            )).fetchone()

            if existing is None:

                if summary.version != 1:
                    raise SummaryConflictError(
                        "Initial summary version must be 1"
                    )

            else:

                if summary.version != existing["version"] + 1:
                    raise SummaryConflictError(
                        "Summary version conflict"
                    )

                if (
                    summary.summarized_message_count
                    <= existing["summarized_message_count"]
                ):
                    raise SummaryConflictError(
                        "Summary coverage must increase"
                    )

                created_at = datetime.fromisoformat(
                    existing["created_at"]
                )

                updated_at = datetime.fromisoformat(
                    existing["updated_at"]
                )

                if summary.created_at != created_at:
                    raise SummaryConflictError(
                        "Original creation time must be preserved"
                    )

                if summary.updated_at < updated_at:
                    raise SummaryConflictError(
                        "Summary update timestamp is outdated"
                    )

            connection.execute("""
                INSERT INTO conversation_summaries (
                    conversation_id,
                    user_id,
                    content,
                    summarized_message_count,
                    version,
                    created_at,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)

                ON CONFLICT(conversation_id)
                DO UPDATE SET
                    content = excluded.content,
                    summarized_message_count =
                        excluded.summarized_message_count,
                    version = excluded.version,
                    updated_at = excluded.updated_at
            """, (
                summary.conversation_id,
                summary.user_id,
                summary.content,
                summary.summarized_message_count,
                summary.version,
                summary.created_at.astimezone(
                    timezone.utc
                ).isoformat(),
                summary.updated_at.astimezone(
                    timezone.utc
                ).isoformat(),
            ))

    def get(
        self,
        user_id: str,
        conversation_id: str,
    ) -> ConversationSummary | None:

        with self._connect() as connection:

            row = connection.execute("""
                SELECT s.*
                FROM conversation_summaries AS s
                JOIN conversations AS c
                    ON c.conversation_id = s.conversation_id
                WHERE s.user_id = ?
                    AND c.user_id = ?
                    AND s.conversation_id = ?
            """, (
                user_id,
                user_id,
                conversation_id,
            )).fetchone()

        if row is None:
            return None

        return ConversationSummary(
            user_id=row["user_id"],
            conversation_id=row["conversation_id"],
            content=row["content"],
            summarized_message_count=(
                row["summarized_message_count"]
            ),
            version=row["version"],
            created_at=datetime.fromisoformat(
                row["created_at"]
            ),
            updated_at=datetime.fromisoformat(
                row["updated_at"]
            ),
        )

    def delete(
        self,
        user_id: str,
        conversation_id: str,
    ) -> bool:

        with self._connect() as connection:

            cursor = connection.execute("""
                DELETE FROM conversation_summaries
                WHERE user_id = ?
                    AND conversation_id = ?
                    AND EXISTS (
                        SELECT 1
                        FROM conversations
                        WHERE conversation_id = ?
                            AND user_id = ?
                    )
            """, (
                user_id,
                conversation_id,
                conversation_id,
                user_id,
            ))

            return cursor.rowcount > 0
