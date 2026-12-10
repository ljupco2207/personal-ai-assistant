import asyncio
import pytest
from personal_ai_assistant.capstone.inference_limiter import InferenceLimiter
from personal_ai_assistant.capstone.exceptions import ProviderQueueFullError, ProviderQueueTimeoutError

@pytest.mark.asyncio
async def test_full():
    limiter=InferenceLimiter(1,0)
    async with limiter.acquire(1):
        with pytest.raises(ProviderQueueFullError):
            async with limiter.acquire(1): pass
    async with limiter.acquire(1): pass

@pytest.mark.asyncio
async def test_timeout():
    limiter=InferenceLimiter(1,1)
    async with limiter.acquire(1):
        with pytest.raises(ProviderQueueTimeoutError):
            async with limiter.acquire(.01): pass
    async with limiter.acquire(1): pass

@pytest.mark.asyncio
async def test_cancel_waiter():
    limiter=InferenceLimiter(1,1)
    async def wait():
        async with limiter.acquire(1): pass
    async with limiter.acquire(1):
        task=asyncio.create_task(wait())
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError): await task
        with pytest.raises(ProviderQueueTimeoutError):
            async with limiter.acquire(.01): pass
    async with limiter.acquire(1): pass
