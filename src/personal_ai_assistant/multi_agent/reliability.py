"""Stage 1: bounded, opt-in asynchronous infrastructure recovery."""
import asyncio
import math
import random
import time
from dataclasses import dataclass
from enum import Enum


class FailureKind(str, Enum):
    TRANSIENT = 'transient'
    PERMANENT = 'permanent'
    UNKNOWN = 'unknown'


class FailureClassifier:
    def classify(self, error: Exception) -> FailureKind:
        status = getattr(error, 'status_code', None)
        if status in (408, 500, 502, 503, 504):
            return FailureKind.TRANSIENT
        # 429 may represent exhausted quota; require explicit provider policy.
        if status == 429:
            return FailureKind.UNKNOWN
        if isinstance(status, int) and 400 <= status < 500:
            return FailureKind.PERMANENT
        if isinstance(error, (TimeoutError, ConnectionError)):
            return FailureKind.TRANSIENT
        return FailureKind.UNKNOWN


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 3
    base_delay: float = 1.0
    max_delay: float = 30.0
    multiplier: float = 2.0
    jitter: bool = True

    def __post_init__(self):
        if type(self.max_attempts) is not int or not 1 <= self.max_attempts <= 100:
            raise ValueError('max_attempts must be 1..100')
        if not all(math.isfinite(x) and x >= 0 for x in (self.base_delay, self.max_delay)) or not math.isfinite(self.multiplier) or self.multiplier < 1:
            raise ValueError('Invalid delay configuration')

    def delay(self, index: int) -> float:
        if type(index) is not int or not 0 <= index < self.max_attempts:
            raise ValueError('Invalid retry index')
        delay = min(self.base_delay, self.max_delay)
        for _ in range(index):
            delay = min(self.max_delay, delay * self.multiplier)
        return random.uniform(0, delay) if self.jitter else delay


class RetryExecutor:
    def __init__(self, policy=RetryPolicy(), classifier=None, *, sleep=asyncio.sleep):
        self.policy = policy
        self.classifier = classifier or FailureClassifier()
        self.sleep = sleep

    async def execute(self, operation, *, safe_to_retry=False, timeout_seconds=30.0):
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError('Invalid timeout')
        async with asyncio.timeout(timeout_seconds):
            for attempt in range(self.policy.max_attempts):
                try:
                    return await operation()
                except Exception as error:
                    if not safe_to_retry or attempt + 1 == self.policy.max_attempts or self.classifier.classify(error) != FailureKind.TRANSIENT:
                        raise
                    await self.sleep(self.policy.delay(attempt))


class CircuitState(str, Enum):
    CLOSED = 'closed'
    OPEN = 'open'
    HALF_OPEN = 'half_open'


class CircuitOpenError(RuntimeError):
    pass


class CircuitBreaker:
    """Single-event-loop breaker; generation fences stale concurrent outcomes."""
    def __init__(self, failure_threshold=5, recovery_timeout=30.0, *, clock=time.monotonic, classifier=None):
        if type(failure_threshold) is not int or failure_threshold < 1 or not math.isfinite(recovery_timeout) or recovery_timeout <= 0:
            raise ValueError('Invalid circuit configuration')
        self.threshold = failure_threshold
        self.cooldown = recovery_timeout
        self.clock = clock
        self.classifier = classifier or FailureClassifier()
        self.state = CircuitState.CLOSED
        self.failures = 0
        self._opened_at = 0.0
        self._generation = 0

    def _open(self):
        self.state = CircuitState.OPEN
        self._opened_at = self.clock()
        self._generation += 1

    async def execute(self, operation):
        # No await in state transitions: atomic within one event loop.
        if self.state == CircuitState.HALF_OPEN:
            raise CircuitOpenError('Recovery probe already running')
        if self.state == CircuitState.OPEN:
            if self.clock() - self._opened_at < self.cooldown:
                raise CircuitOpenError('Dependency unavailable')
            self.state = CircuitState.HALF_OPEN
        generation = self._generation
        probe = self.state == CircuitState.HALF_OPEN
        try:
            result = await operation()
        except BaseException as error:
            if generation == self._generation:
                if probe:
                    self._open()
                elif isinstance(error, Exception) and self.classifier.classify(error) == FailureKind.TRANSIENT:
                    self.failures += 1
                    if self.failures >= self.threshold:
                        self._open()
            raise
        else:
            if generation == self._generation:
                self.failures = 0
                if probe:
                    self.state = CircuitState.CLOSED
                    self._generation += 1
            return result


class CircuitBreakerRegistry:
    def __init__(self):
        self._breakers = {}

    def get(self, dependency: str) -> CircuitBreaker:
        if not dependency.strip():
            raise ValueError('Dependency required')
        if dependency not in self._breakers:
            self._breakers[dependency] = CircuitBreaker()
        return self._breakers[dependency]


class Bulkhead:
    def __init__(self, max_concurrency: int):
        if type(max_concurrency) is not int or max_concurrency < 1:
            raise ValueError('Invalid concurrency')
        self._semaphore = asyncio.Semaphore(max_concurrency)

    async def execute(self, operation, *, timeout_seconds=30.0):
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError('Invalid timeout')
        async with asyncio.timeout(timeout_seconds):
            async with self._semaphore:
                return await operation()
