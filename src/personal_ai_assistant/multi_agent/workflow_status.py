from enum import StrEnum

class WorkflowStatus(StrEnum):
    PENDING = 'pending'
    ROUTING = 'routing'
    RUNNING = 'running'
    COMPLETED = 'completed'
    FAILED = 'failed'
    TIMEOUT = 'timeout'
    CANCELLED = 'cancelled'
