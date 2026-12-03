import json
import sqlite3

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator

from personal_ai_assistant.memory.conversation_record import (
    ConversationRecord,
)


class SQLiteConversationStore:

    def __init__(self, path: Path) -> None:
        self._path = path

        self._path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self._initialize_database()


    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection, None, None]:
        connection = sqlite3.connect(
            self._path,
            timeout=5.0,
        )

        connection.row_factory = sqlite3.Row

        try:
            connection.execute("PRAGMA foreign_keys = ON")

            with connection:
                yield connection
        finally:
            connection.close()

    def _initialize_database(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    conversation_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS conversation_messages (
                    message_id INTEGER PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    position INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,

                    FOREIGN KEY (conversation_id)
                        REFERENCES conversations(conversation_id)
                        ON DELETE CASCADE,

                    UNIQUE (conversation_id, position)
                );

                CREATE INDEX IF NOT EXISTS
                    idx_conversations_user
                ON conversations(user_id, updated_at);
                """
            )

    def save(
        self,
        conversation: ConversationRecord,
        messages: list[dict[str, Any]],
    ) -> None:

        now = datetime.now(timezone.utc).isoformat()

        rows = []

        for position, message in enumerate(messages):
            role = message["role"]

            if role not in ("user", "assistant"):
                raise ValueError(f"Invalid message role: {role}")

            content = self._serialize_content(
                message["content"]
            )

            rows.append(
                (
                    conversation.conversation_id,
                    position,
                    role,
                    content,
                    now,
                )
            )

        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO conversations (
                    conversation_id,
                    user_id,
                    title,
                    created_at,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?)

                ON CONFLICT(conversation_id)
                DO UPDATE SET
                    title = excluded.title,
                    updated_at = excluded.updated_at

                WHERE conversations.user_id = excluded.user_id
                """,
                (
                    conversation.conversation_id,
                    conversation.user_id,
                    conversation.title,
                    self._format_timestamp(
                        conversation.created_at
                    ),
                    self._format_timestamp(
                        conversation.updated_at
                    ),
                ),
            )

            if cursor.rowcount != 1:
                raise PermissionError(
                    "Conversation belongs to another user"
                )

            connection.execute(
                """
                DELETE FROM conversation_messages
                WHERE conversation_id = ?
                """,
                (conversation.conversation_id,),
            )

            connection.executemany(
                """
                INSERT INTO conversation_messages (
                    conversation_id,
                    position,
                    role,
                    content,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                rows,
            )

    def get(
        self,
        user_id: str,
        conversation_id: str,
    ) -> ConversationRecord | None:

        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT *
                FROM conversations
                WHERE user_id = ?
                  AND conversation_id = ?
                """,
                (user_id, conversation_id),
            ).fetchone()

        if row is None:
            return None

        return self._to_record(row)

    def load_messages(
        self,
        user_id: str,
        conversation_id: str,
    ) -> list[dict[str, Any]]:

        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT m.role, m.content
                FROM conversation_messages AS m

                JOIN conversations AS c
                    ON m.conversation_id = c.conversation_id

                WHERE c.user_id = ?
                  AND c.conversation_id = ?

                ORDER BY m.position ASC
                """,
                (user_id, conversation_id),
            ).fetchall()

        return [
            {
                "role": row["role"],
                "content": json.loads(row["content"]),
            }
            for row in rows
        ]

    def list_conversations(
        self,
        user_id: str,
    ) -> list[ConversationRecord]:

        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT *
                FROM conversations
                WHERE user_id = ?
                ORDER BY updated_at DESC, conversation_id
                """,
                (user_id,),
            ).fetchall()

        return [
            self._to_record(row)
            for row in rows
        ]

    def delete(
        self,
        user_id: str,
        conversation_id: str,
    ) -> bool:

        with self._connect() as connection:
            cursor = connection.execute(
                """
                DELETE FROM conversations
                WHERE user_id = ?
                  AND conversation_id = ?
                """,
                (user_id, conversation_id),
            )

            return cursor.rowcount > 0

    @staticmethod
    def _serialize_content(content: Any) -> str:
        return json.dumps(
            content,
            ensure_ascii=False,
            allow_nan=False,
            default=SQLiteConversationStore._json_default,
        )

    @staticmethod
    def _json_default(value: Any) -> Any:
        model_dump = getattr(value, "model_dump", None)

        if callable(model_dump):
            return model_dump(
                mode="json",
                exclude_none=True,
            )

        raise TypeError(
            f"Unsupported content type: {type(value).__name__}"
        )

    @staticmethod
    def _format_timestamp(value: datetime) -> str:
        return value.astimezone(timezone.utc).isoformat()

    @staticmethod
    def _to_record(row: sqlite3.Row) -> ConversationRecord:
        return ConversationRecord(
            conversation_id=row["conversation_id"],
            user_id=row["user_id"],
            title=row["title"],
            created_at=datetime.fromisoformat(
                row["created_at"]
            ),
            updated_at=datetime.fromisoformat(
                row["updated_at"]
            ),
        )