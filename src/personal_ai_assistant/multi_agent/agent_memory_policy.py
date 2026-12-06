from dataclasses import dataclass
from .memory_scope import MemoryScope

@dataclass(frozen=True)
class AgentMemoryPolicy:
    user_id: str
    workflow_id: str
    agent_name: str
    shared_read: bool = False
    shared_write: bool = False

    def __post_init__(self):
        for value in (self.user_id, self.workflow_id, self.agent_name):
            if not isinstance(value, str) or not value.strip():
                raise ValueError('Invalid identity')
        if type(self.shared_read) is not bool or type(self.shared_write) is not bool:
            raise ValueError('Invalid permissions')

    def authorize(self, scope: MemoryScope, *, write: bool = False):
        if not isinstance(scope, MemoryScope):
            raise PermissionError('Unsupported scope')
        if scope == MemoryScope.WORKFLOW and not (self.shared_write if write else self.shared_read):
            raise PermissionError('Shared memory access denied')
