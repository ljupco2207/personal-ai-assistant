from dataclasses import dataclass
from .memory_scope import MemoryScope

@dataclass(frozen=True)
class AgentMemoryRecord:
    user_id: str
    workflow_id: str
    scope: MemoryScope
    owner: str
    key: str
    content: str
    version: int
    updated_by: str

    def __post_init__(self):
        for value in (self.user_id, self.workflow_id, self.owner, self.key, self.updated_by):
            if not isinstance(value, str) or not value.strip():
                raise ValueError('Invalid memory identity')
        if not isinstance(self.scope, MemoryScope) or not isinstance(self.content, str):
            raise ValueError('Invalid memory scope or content')
        if type(self.version) is not int or self.version < 1:
            raise ValueError('Invalid version')
