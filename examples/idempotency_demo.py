from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from personal_ai_assistant.capstone.operation_store import (
    OperationStore,
)


def main() -> None:

    with TemporaryDirectory() as directory:

        database_path = Path(directory) / "operations.db"

        store = OperationStore(database_path)

        operation_id = uuid4().hex

        first = store.reserve(
            operation_id,
            "create_reminder",
        )

        print("First reservation:", first)

        second = store.reserve(
            operation_id,
            "create_reminder",
        )

        print("Second reservation:", second)

        store.complete(
            operation_id,
            {"status": "success"},
        )

        print("Stored operation:", store.get(operation_id))

        # Simulate an application restart.
        new_store = OperationStore(database_path)

        print(
            "Reservation after restart:",
            new_store.reserve(
                operation_id,
                "create_reminder",
            ),
        )

        print(
            "Recovered result:",
            new_store.get(operation_id).result,
        )


if __name__ == "__main__":
    main()