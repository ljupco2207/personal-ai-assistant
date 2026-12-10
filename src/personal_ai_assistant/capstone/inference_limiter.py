import asyncio
from contextlib import asynccontextmanager
from time import perf_counter
from .exceptions import ProviderQueueFullError, ProviderQueueTimeoutError


class InferenceLimiter:
    """Single event-loop admission control; share across local providers."""

    def __init__(self, max_concurrency: int = 1, max_waiting: int = 8):
        if type(max_concurrency) is not int or max_concurrency < 1 or type(max_waiting) is not int or max_waiting < 0:
            raise ValueError('Invalid inference capacity')
        self._capacity = max_concurrency + max_waiting
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._admitted = 0

    @asynccontextmanager
    async def acquire(self, timeout: float):
        if self._admitted >= self._capacity:
            raise ProviderQueueFullError('Local inference queue is full')
        self._admitted += 1
        acquired = False
        start = perf_counter()
        try:
            try:
                async with asyncio.timeout(timeout):
                    await self._semaphore.acquire()
                    acquired = True
            except TimeoutError as error:
                raise ProviderQueueTimeoutError('Local inference queue deadline exceeded') from error
            yield (perf_counter() - start) * 1000
        finally:
            if acquired:
                self._semaphore.release()
            self._admitted -= 1
