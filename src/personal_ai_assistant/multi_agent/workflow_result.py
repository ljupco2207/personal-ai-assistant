from dataclasses import dataclass
from .workflow_status import WorkflowStatus
from .workflow_event import WorkflowEvent
from .agent_result import AgentResult
from .agent_message import AgentMessage

@dataclass(frozen=True)
class WorkflowResult:
    workflow_id: str
    status: WorkflowStatus
    results: tuple[AgentResult, ...]
    events: tuple[WorkflowEvent, ...]
    messages: tuple[AgentMessage, ...]
    delegation_count: int
    duration_ms: float
    error_code: str | None = None

    @property
    def is_success(self) -> bool:
        return self.status == WorkflowStatus.COMPLETED

    @property
    def output(self) -> str | None:
        return self.results[-1].output if self.is_success and self.results else None
