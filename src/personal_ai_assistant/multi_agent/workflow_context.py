from dataclasses import dataclass, field
from uuid import uuid4
from .workflow_status import WorkflowStatus as S
from .workflow_event import WorkflowEvent
from .agent_result import AgentResult
from .agent_message import AgentMessage

@dataclass
class WorkflowContext:
    workflow_id: str = field(default_factory=lambda: uuid4().hex)
    status: S = field(default=S.PENDING, init=False)
    delegation_count: int = field(default=0, init=False)
    results: list[AgentResult] = field(default_factory=list, init=False)
    events: list[WorkflowEvent] = field(default_factory=list, init=False)
    messages: list[AgentMessage] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self.events.append(WorkflowEvent(self.workflow_id, self.status))

    def transition(self, status: S, request_id: str | None = None) -> None:
        allowed = {
            S.PENDING: {S.ROUTING, S.FAILED, S.TIMEOUT, S.CANCELLED},
            S.ROUTING: {S.RUNNING, S.FAILED, S.TIMEOUT, S.CANCELLED},
            S.RUNNING: {S.ROUTING, S.COMPLETED, S.FAILED, S.TIMEOUT, S.CANCELLED},
        }
        if status not in allowed.get(self.status, set()):
            raise ValueError('Invalid workflow transition')
        self.status = status
        self.events.append(WorkflowEvent(self.workflow_id, status, request_id))
