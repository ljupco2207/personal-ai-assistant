from dataclasses import dataclass
from enum import StrEnum
import math
from ..routing.routing_request import RoutingRequirements
from ..rag.context_builder import SourceReference

class ExecutionMode(StrEnum):
    CHAT = 'chat'
    KNOWLEDGE = 'knowledge'
    AGENT = 'agent'

@dataclass(frozen=True)
class ApplicationRequest:
    message: str
    session_id: str
    mode: ExecutionMode = ExecutionMode.CHAT
    workflow_id: str | None = None

    def __post_init__(self):
        if not all(isinstance(v, str) and v.strip() for v in (self.message, self.session_id)):
            raise ValueError('Nonblank message and session required')
        if not isinstance(self.mode, ExecutionMode):
            raise ValueError('Invalid mode')
        if self.workflow_id is not None and (self.mode != ExecutionMode.AGENT or not isinstance(self.workflow_id, str) or not self.workflow_id.strip()):
            raise ValueError('Workflow ID requires agent mode')

@dataclass(frozen=True)
class ExecutionContext:
    request_id: str
    principal_id: str
    deadline: float  # event loop monotonic clock
    requirements: RoutingRequirements = RoutingRequirements()

    def __post_init__(self):
        if not all(isinstance(v, str) and v.strip() for v in (self.request_id, self.principal_id)):
            raise ValueError('Invalid identity')
        if not math.isfinite(self.deadline) or not isinstance(self.requirements, RoutingRequirements):
            raise ValueError('Invalid execution context')

@dataclass(frozen=True)
class ApplicationResponse:
    request_id: str
    mode: ExecutionMode
    content: str
    sources: tuple[SourceReference, ...] = ()
    model_names: tuple[str, ...] = ()
    duration_ms: float = 0.0
