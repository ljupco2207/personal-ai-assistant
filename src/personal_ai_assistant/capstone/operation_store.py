
import json
import sqlite3

from contextlib import closing
from pathlib import Path
from typing import Any

from personal_ai_assistant.capstone.operation import (
    Operation,
    OperationStatus,
)


class OperationStore:

    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self.database_path,
            timeout=5.0,
        )

        connection.row_factory = sqlite3.Row

        return connection

    def _initialize(self) -> None:
        with closing(self._connect()) as connection:
            with connection:
                connection.execute("""
                    CREATE TABLE IF NOT EXISTS operations (
                        operation_id TEXT PRIMARY KEY,
                        tool_name TEXT NOT NULL,
                        status TEXT NOT NULL,
                        result TEXT,
                        fingerprint TEXT NOT NULL DEFAULT ''
                    )
                """)

                # Migrate databases created before
                # fingerprint support was introduced.
                columns = {
                    row["name"]
                    for row in connection.execute(
                        "PRAGMA table_info(operations)"
                    )
                }

                if "fingerprint" not in columns:
                    connection.execute("""
                        ALTER TABLE operations
                        ADD COLUMN fingerprint
                        TEXT NOT NULL DEFAULT ''
                    """)

    def reserve(
        self,
        operation_id: str,
        tool_name: str,
        fingerprint: str = "",
    ) -> bool:

        with closing(self._connect()) as connection:
            with connection:
                cursor = connection.execute(
                    """
                    INSERT INTO operations (
                        operation_id,
                        tool_name,
                        status,
                        fingerprint
                    )
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(operation_id) DO NOTHING
                    """,
                    (
                        operation_id,
                        tool_name,
                        OperationStatus.IN_PROGRESS.value,
                        fingerprint,
                    ),
                )

                return cursor.rowcount == 1

    def get(
        self,
        operation_id: str,
    ) -> Operation | None:

        with closing(self._connect()) as connection:
            row = connection.execute(
                """
                SELECT *
                FROM operations
                WHERE operation_id = ?
                """,
                (operation_id,),
            ).fetchone()

        if row is None:
            return None

        return Operation(
            operation_id=row["operation_id"],
            tool_name=row["tool_name"],
            status=OperationStatus(row["status"]),
            result=(
                json.loads(row["result"])
                if row["result"] is not None
                else None
            ),
            fingerprint=row["fingerprint"],
        )

    def complete(
        self,
        operation_id: str,
        result: dict[str, Any],
    ) -> None:

        self._transition(
            operation_id,
            OperationStatus.COMPLETED,
            result,
        )

    def mark_failed(
        self,
        operation_id: str,
    ) -> None:

        self._transition(
            operation_id,
            OperationStatus.FAILED,
        )

    def mark_unknown(
        self,
        operation_id: str,
    ) -> None:

        self._transition(
            operation_id,
            OperationStatus.UNKNOWN,
        )

    def _transition(
        self,
        operation_id: str,
        status: OperationStatus,
        result: dict[str, Any] | None = None,
    ) -> None:

        serialized_result = (
            json.dumps(result, allow_nan=False)
            if result is not None
            else None
        )

        with closing(self._connect()) as connection:
            with connection:
                cursor = connection.execute(
                    """
                    UPDATE operations
                    SET status = ?, result = ?
                    WHERE operation_id = ?
                    AND status = ?
                    """,
                    (
                        status.value,
                        serialized_result,
                        operation_id,
                        OperationStatus.IN_PROGRESS.value,
                    ),
                )

                if cursor.rowcount != 1:
                    raise ValueError(
                        "Invalid operation state transition"
                    )
