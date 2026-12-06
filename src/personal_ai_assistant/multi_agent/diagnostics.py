from dataclasses import dataclass
from time import time
from .observability import _Emitter

@dataclass(frozen=True)
class ExecutionEvent:
    workflow_id: str
    kind: str
    task_id: str
    timestamp: float
    status: str

class ExecutionEventRecorder(_Emitter):
    def record(self, workflow_id, kind, task_id, status):
        event = ExecutionEvent(workflow_id, kind, task_id, time(), status)
        self.emit('export_event', event)
        return event

class ReplayEngine:
    """Read recorded metadata only; never invoke live tools."""
    def replay(self, events, workflow_id):
        return tuple(e for e in events if e.workflow_id == workflow_id)
