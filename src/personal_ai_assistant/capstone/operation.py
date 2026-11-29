from dataclasses import dataclass
from enum import StrEnum
from typing import Any



class OperationStatus(StrEnum):
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Operation:
    operation_id: str
    tool_name: str
    status: OperationStatus
    result: dict[str, Any] | None = None
    fingerprint: str = ""