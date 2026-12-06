from .agent_memory_store import AgentMemoryStore
from .agent_memory_policy import AgentMemoryPolicy
from .agent_memory_record import AgentMemoryRecord
from .memory_scope import MemoryScope

class AgentMemoryManager:
    """Bind identity in trusted application code; never expose raw store to models."""
    def __init__(self, store: AgentMemoryStore, policy: AgentMemoryPolicy):
        self._store = store
        self._policy = policy

    def _key(self, scope, key):
        if not isinstance(key, str) or not key.strip():
            raise ValueError('Invalid key')
        p = self._policy
        return (p.user_id, p.workflow_id, scope.value, p.agent_name if scope == MemoryScope.PRIVATE else '', key)

    async def read(self, *, scope: MemoryScope, key: str):
        self._policy.authorize(scope)
        return await self._store.get(self._key(scope, key))

    async def write(self, *, scope: MemoryScope, key: str, content: str, expected_version: int = 0):
        p = self._policy
        p.authorize(scope, write=True)
        if type(expected_version) is not int or expected_version < 0:
            raise ValueError('Invalid version')
        old = await self._store.get(self._key(scope, key))
        record = AgentMemoryRecord(p.user_id, p.workflow_id, scope, old.owner if old else p.agent_name, key, content, expected_version + 1, p.agent_name)
        return await self._store.write(record, expected_version=expected_version)

    async def records(self):
        p = self._policy
        records = await self._store.snapshot(p.user_id, p.workflow_id)
        return tuple(r for r in records if (r.scope == MemoryScope.PRIVATE and r.owner == p.agent_name) or (r.scope == MemoryScope.WORKFLOW and p.shared_read))
