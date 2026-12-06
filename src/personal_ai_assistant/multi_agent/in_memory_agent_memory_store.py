import asyncio
from .agent_memory_record import AgentMemoryRecord
from .agent_memory_store import MemoryKey, MemoryVersionConflictError, MemoryCapacityError
from .memory_scope import MemoryScope

class InMemoryAgentMemoryStore:
    """Trusted storage layer, confined to one event loop."""
    def __init__(self, capacity: int = 1000, max_content_characters: int = 8000):
        for value in (capacity, max_content_characters):
            if type(value) is not int or value < 1:
                raise ValueError('Invalid limit')
        self._capacity = capacity
        self._limit = max_content_characters
        self._records: dict[MemoryKey, AgentMemoryRecord] = {}
        self._lock = asyncio.Lock()

    async def get(self, key: MemoryKey):
        async with self._lock:
            return self._records.get(key)

    async def write(self, record: AgentMemoryRecord, *, expected_version: int):
        if type(expected_version) is not int or expected_version < 0 or record.version != expected_version + 1:
            raise ValueError('Invalid expected version')
        if len(record.content) > self._limit:
            raise MemoryCapacityError('Content limit exceeded')
        key = (record.user_id, record.workflow_id, record.scope.value, record.owner if record.scope == MemoryScope.PRIVATE else '', record.key)
        async with self._lock:
            old = self._records.get(key)
            if (old.version if old else 0) != expected_version:
                raise MemoryVersionConflictError('Stale version')
            if old and old.owner != record.owner:
                raise ValueError('Owner cannot change')
            if not old and len(self._records) >= self._capacity:
                raise MemoryCapacityError('Store full')
            self._records[key] = record
            return record

    async def snapshot(self, user_id: str, workflow_id: str):
        async with self._lock:
            return tuple(r for r in self._records.values() if (r.user_id, r.workflow_id) == (user_id, workflow_id))

    async def clear_workflow(self, user_id: str, workflow_id: str):
        async with self._lock:
            for key in list(self._records):
                if key[:2] == (user_id, workflow_id):
                    del self._records[key]
