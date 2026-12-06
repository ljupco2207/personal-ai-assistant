import asyncio
import pytest
from personal_ai_assistant.multi_agent.reliability import (
    FailureKind, FailureClassifier, RetryPolicy, RetryExecutor, CircuitState,
    CircuitOpenError, CircuitBreaker, CircuitBreakerRegistry, Bulkhead)


@pytest.mark.parametrize('status,expected', [(401, FailureKind.PERMANENT), (503, FailureKind.TRANSIENT), (429, FailureKind.UNKNOWN)])
def test_classification(status, expected):
    error = RuntimeError(); error.status_code = status
    assert FailureClassifier().classify(error) == expected


def test_backoff():
    p = RetryPolicy(max_attempts=5, max_delay=3, jitter=False)
    assert [p.delay(i) for i in range(5)] == [1, 2, 3, 3, 3]


@pytest.mark.parametrize('kwargs', [{'max_attempts':0}, {'base_delay':float('nan')}, {'multiplier':0}])
def test_invalid_policy(kwargs):
    with pytest.raises(ValueError): RetryPolicy(**kwargs)


@pytest.mark.asyncio
async def test_retry_success():
    calls = []; delays = []
    async def op():
        calls.append(1)
        if len(calls)<3: raise TimeoutError()
        return 'ok'
    async def sleep(delay): delays.append(delay)
    assert await RetryExecutor(RetryPolicy(jitter=False), sleep=sleep).execute(op, safe_to_retry=True) == 'ok'
    assert delays == [1,2]


@pytest.mark.asyncio
@pytest.mark.parametrize('safe,error,expected', [(False, TimeoutError, 1), (True, ValueError, 1), (True, TimeoutError, 3)])
async def test_retry_limits(safe,error,expected):
    calls=[]
    async def op(): calls.append(1); raise error()
    with pytest.raises(error): await RetryExecutor(RetryPolicy(base_delay=0)).execute(op,safe_to_retry=safe)
    assert len(calls)==expected


@pytest.mark.asyncio
async def test_deadline():
    with pytest.raises(TimeoutError): await RetryExecutor().execute(lambda: asyncio.sleep(10), timeout_seconds=.01)


@pytest.mark.asyncio
async def test_circuit_recovery():
    now=[0]; b=CircuitBreaker(1, 5, clock=lambda:now[0])
    async def fail(): raise TimeoutError()
    async def ok(): return 1
    with pytest.raises(TimeoutError): await b.execute(fail)
    assert b.state==CircuitState.OPEN
    with pytest.raises(CircuitOpenError): await b.execute(ok)
    now[0]=5
    assert await b.execute(ok)==1
    assert b.state==CircuitState.CLOSED


@pytest.mark.asyncio
async def test_probe_cancellation():
    now=[0]; b=CircuitBreaker(1,1,clock=lambda:now[0])
    async def fail(): raise TimeoutError()
    with pytest.raises(TimeoutError): await b.execute(fail)
    now[0]=1; entered=asyncio.Event()
    async def probe(): entered.set(); await asyncio.sleep(100)
    task=asyncio.create_task(b.execute(probe)); await entered.wait()
    with pytest.raises(CircuitOpenError): await b.execute(probe)
    task.cancel()
    with pytest.raises(asyncio.CancelledError): await task
    assert b.state==CircuitState.OPEN


def test_registry():
    r=CircuitBreakerRegistry(); assert r.get('a') is r.get('a'); assert r.get('a') is not r.get('b')


@pytest.mark.asyncio
async def test_bulkhead():
    b=Bulkhead(2); active=peak=0
    async def op():
        nonlocal active,peak
        active+=1; peak=max(peak,active)
        try: await asyncio.sleep(.001)
        finally: active-=1
    await asyncio.gather(*(b.execute(op) for _ in range(8)))
    assert peak==2


@pytest.mark.asyncio
async def test_bulkhead_release():
    b=Bulkhead(1)
    with pytest.raises(TimeoutError): await b.execute(lambda:asyncio.sleep(10),timeout_seconds=.01)
    assert await b.execute(lambda:asyncio.sleep(0,result=42))==42
