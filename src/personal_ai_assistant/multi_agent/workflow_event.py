from dataclasses import dataclass, field
from datetime import datetime, timezone
from .workflow_status import WorkflowStatus

@dataclass(frozen=True)
class WorkflowEvent:
    workflow_id: str
    status: WorkflowStatus
    request_id: str | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
