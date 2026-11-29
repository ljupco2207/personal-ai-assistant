
from personal_ai_assistant.capstone.tool_errors import (
    ToolError,
)


class IdempotencyError(ToolError):
    pass


class OperationConflictError(IdempotencyError):
    pass


class OperationInProgressError(IdempotencyError):
    pass


class OperationOutcomeUnknownError(IdempotencyError):
    pass


class OperationPreviouslyFailedError(IdempotencyError):
    pass
