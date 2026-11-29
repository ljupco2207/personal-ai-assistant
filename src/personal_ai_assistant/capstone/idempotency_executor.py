
import asyncio

from copy import deepcopy
from typing import Any, Awaitable, Callable

from personal_ai_assistant.capstone.operation import (
    OperationStatus,
)
from personal_ai_assistant.capstone.operation_store import (
    OperationStore,
)
from personal_ai_assistant.capstone.operation_fingerprint import (
    create_operation_fingerprint,
)
from personal_ai_assistant.capstone.idempotency_errors import (
    OperationConflictError,
    OperationInProgressError,
    OperationOutcomeUnknownError,
    OperationPreviouslyFailedError,
)


OperationHandler = Callable[
    [str, dict[str, Any]],
    Awaitable[dict[str, Any]],
]


class IdempotencyExecutor:

    def __init__(self, store: OperationStore) -> None:
        self.store = store

    async def execute(
        self,
        operation_id: str,
        tool_name: str,
        arguments: dict[str, Any],
        handler: OperationHandler,
    ) -> dict[str, Any]:

        arguments = deepcopy(arguments)

        fingerprint = create_operation_fingerprint(
            tool_name,
            arguments,
        )

        reserved = await asyncio.to_thread(
            self.store.reserve,
            operation_id,
            tool_name,
            fingerprint,
        )

        if not reserved:
            return await self._resolve_existing(
                operation_id,
                fingerprint,
            )

        try:
            result = await handler(
                operation_id,
                arguments,
            )

            await asyncio.to_thread(
                self.store.complete,
                operation_id,
                result,
            )

            return result

        except asyncio.CancelledError:
            await self._mark_unknown_if_possible(
                operation_id
            )
            raise

        except Exception as error:
            await self._mark_unknown_if_possible(
                operation_id
            )

            raise OperationOutcomeUnknownError(
                "Operation outcome requires verification"
            ) from error

    async def _resolve_existing(
        self,
        operation_id: str,
        fingerprint: str,
    ) -> dict[str, Any]:

        operation = await asyncio.to_thread(
            self.store.get,
            operation_id,
        )

        if operation is None:
            raise OperationOutcomeUnknownError(
                "Operation record is unavailable"
            )

        if operation.fingerprint != fingerprint:
            raise OperationConflictError(
                "Operation ID belongs to a different request"
            )

        match operation.status:

            case OperationStatus.COMPLETED:
                if operation.result is None:
                    raise OperationOutcomeUnknownError(
                        "Completed result is unavailable"
                    )

                return operation.result

            case OperationStatus.IN_PROGRESS:
                raise OperationInProgressError(
                    "Operation is already reserved"
                )

            case OperationStatus.UNKNOWN:
                raise OperationOutcomeUnknownError(
                    "Operation requires verification"
                )

            case OperationStatus.FAILED:
                raise OperationPreviouslyFailedError(
                    "Operation previously failed"
                )

    async def _mark_unknown_if_possible(
        self,
        operation_id: str,
    ) -> None:

        try:
            await asyncio.to_thread(
                self.store.mark_unknown,
                operation_id,
            )
        except Exception:
            # Best-effort update.
            # A remaining IN_PROGRESS record still
            # prevents duplicate execution.
            pass
