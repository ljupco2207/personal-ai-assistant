
import asyncio

from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from personal_ai_assistant.capstone.operation_store import (
    OperationStore,
)
from personal_ai_assistant.capstone.idempotency_executor import (
    IdempotencyExecutor,
)
from personal_ai_assistant.capstone.idempotency_errors import (
    OperationConflictError,
)


async def main() -> None:

    with TemporaryDirectory() as directory:

        store = OperationStore(
            Path(directory) / "operations.db"
        )

        executor = IdempotencyExecutor(store)

        operation_id = uuid4().hex
        execution_count = 0

        async def send_email(
            operation_id,
            arguments,
        ):
            nonlocal execution_count

            execution_count += 1

            print("Executing simulated email tool")

            await asyncio.sleep(0.5)

            return {
                "status": "success",
                "recipient": arguments["recipient"],
            }

        arguments = {
            "recipient": "john@example.com",
            "subject": "Hello",
        }

        first = await executor.execute(
            operation_id,
            "send_email",
            arguments,
            send_email,
        )

        second = await executor.execute(
            operation_id,
            "send_email",
            arguments,
            send_email,
        )

        print("First result:", first)
        print("Second result:", second)
        print("Execution count:", execution_count)

        try:
            await executor.execute(
                operation_id,
                "send_email",
                {
                    "recipient": "another@example.com",
                    "subject": "Hello",
                },
                send_email,
            )

        except OperationConflictError:
            print("Conflicting operation blocked")


if __name__ == "__main__":
    asyncio.run(main())
