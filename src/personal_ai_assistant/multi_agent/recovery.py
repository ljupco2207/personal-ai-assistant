"""Opt-in fallback and single-event-loop idempotency primitives."""
import asyncio
import math
import hashlib
import json
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, Protocol
from .reliability import FailureClassifier, FailureKind, CircuitOpenError


@dataclass(frozen=True)
class FallbackCandidate:
    agent_id: str
    capabilities: frozenset[str]


@dataclass(frozen=True)
class FallbackPolicy:
    max_attempts: int = 3
    timeout_seconds: float = 30.0

    def __post_init__(self):
        if type(self.max_attempts) is not int or self.max_attempts < 1:
            raise ValueError('Invalid attempt budget')
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError('Invalid deadline')


class FallbackExhaustedError(RuntimeError):
    pass


class FallbackExecutor:
    def __init__(self, policy=FallbackPolicy(), classifier=None):
        self.policy = policy
        self.classifier = classifier or FailureClassifier()

    async def execute(self, candidates, operation, *, required_capabilities,
                      authorized, healthy, safe_to_repeat=False):
        """Trusted callbacks and candidate metadata must come from application code."""
        attempts = 0
        seen = set()
        last = None
        async with asyncio.timeout(self.policy.timeout_seconds):
            for candidate in candidates:
                if attempts >= self.policy.max_attempts:
                    break
                if candidate.agent_id in seen:
                    continue
                seen.add(candidate.agent_id)
                if not required_capabilities <= candidate.capabilities:
                    continue
                if not authorized(candidate) or not healthy(candidate):
                    continue
                attempts += 1
                try:
                    return await operation(candidate)
                except Exception as error:
                    if not safe_to_repeat or not (isinstance(error, CircuitOpenError) or self.classifier.classify(error) == FailureKind.TRANSIENT):
                        raise
                    last = error
        raise FallbackExhaustedError('No eligible successful candidate') from last


class OperationStatus(str, Enum):
    IN_PROGRESS = 'in_progress'
    COMPLETED = 'completed'
    UNKNOWN = 'unknown'


class IdempotencyConflictError(RuntimeError):
    pass


class UnknownOutcomeError(RuntimeError):
    pass


class OperationInProgressError(RuntimeError):
    pass


@dataclass(frozen=True)
class IdempotencyRecord:
    scope: str
    key: str
    request_hash: str
    status: OperationStatus
    result: Any = None


class IdempotencyStore(Protocol):
    def reserve(self, record: IdempotencyRecord) -> tuple[IdempotencyRecord, bool]: ...
    def finish(self, record: IdempotencyRecord) -> None: ...


class InMemoryIdempotencyStore:
    """Atomic synchronous transitions within one event loop; not durable."""
    def __init__(self):
        self._records = {}

    def reserve(self, record):
        identity = (record.scope, record.key)
        existing = self._records.get(identity)
        if existing is not None:
            if existing.request_hash != record.request_hash:
                raise IdempotencyConflictError('Key reused with different request')
            return existing, False
        self._records[identity] = record
        return record, True

    def finish(self, record):
        identity = (record.scope, record.key)
        existing = self._records[identity]
        if existing.status != OperationStatus.IN_PROGRESS or existing.request_hash != record.request_hash or record.status == OperationStatus.IN_PROGRESS:
            raise IdempotencyConflictError('Invalid state transition')
        self._records[identity] = record


class IdempotencyManager:
    def __init__(self, store: IdempotencyStore):
        self.store = store

    async def execute(self, *, scope, key, operation_name, payload, operation):
        """Scope and authorization must be established by trusted caller on every invocation.

        Operation receives the original key. All exceptions after reservation are
        conservatively unknown; no automatic replay or reconciliation is attempted.
        Payload and result must be JSON-compatible; results are copied on return.
        """
        if not all(isinstance(x, str) and x.strip() for x in (scope, key, operation_name)):
            raise ValueError('Scope, key and operation name required')
        encoded = json.dumps([operation_name, payload], sort_keys=True, separators=(',', ':'), allow_nan=False)
        record = IdempotencyRecord(scope, key, hashlib.sha256(encoded.encode()).hexdigest(), OperationStatus.IN_PROGRESS)
        record, created = self.store.reserve(record)
        if not created:
            if record.status == OperationStatus.COMPLETED:
                return json.loads(record.result)
            if record.status == OperationStatus.IN_PROGRESS:
                raise OperationInProgressError('Operation already running')
            raise UnknownOutcomeError('Reconciliation required before replay')
        try:
            result = await operation(key)
            serialized = json.dumps(result, allow_nan=False)
        except BaseException:
            self.store.finish(replace(record, status=OperationStatus.UNKNOWN))
            raise
        self.store.finish(replace(record, status=OperationStatus.COMPLETED, result=serialized))
        return json.loads(serialized)
