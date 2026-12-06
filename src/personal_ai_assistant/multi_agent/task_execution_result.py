from dataclasses import dataclass
from enum import StrEnum
from .agent_result import AgentResult
from .workflow_status import WorkflowStatus

class TaskStatus(StrEnum):
    SUCCESS = "success"
    FAILED = "failed"
    SKIPPED = "skipped"
    TIMEOUT = "timeout"

@dataclass(frozen=True)
class TaskExecutionResult:
    task_id: str
    status: TaskStatus
    result: AgentResult | None = None
    error_code: str | None = None

@dataclass(frozen=True)
class PlanExecutionResult:
    workflow_id: str
    status: WorkflowStatus
    tasks: tuple[TaskExecutionResult, ...]
    delegation_count: int
    duration_ms: float
