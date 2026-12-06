import asyncio
import pytest
from personal_ai_assistant.multi_agent.recovery import (
    FallbackCandidate, FallbackPolicy, FallbackExecutor, FallbackExhaustedError,
    InMemoryIdempotencyStore, IdempotencyManager, IdempotencyConflictError,
    UnknownOutcomeError, OperationInProgressError)


def run(coro):
    return asyncio.run(coro)


def test_fallback_filters_and_recovers():
    async def scenario():
        calls = []
        candidates = [FallbackCandidate(n, frozenset(c)) for n,c in [('denied',['security']),('wrong',['coding']),('unhealthy',['security']),('primary',['security']),('backup',['security'])]]
        async def op(c):
            calls.append(c.agent_id)
            if c.agent_id == 'primary': raise TimeoutError()
            return 'ok'
        assert await FallbackExecutor().execute(candidates, op, required_capabilities={'security'}, authorized=lambda c:c.agent_id!='denied', healthy=lambda c:c.agent_id!='unhealthy', safe_to_repeat=True) == 'ok'
        assert calls == ['primary','backup']
    run(scenario())


@pytest.mark.parametrize('safe,error', [(False,TimeoutError),(True,ValueError)])
def test_no_unsafe_fallback(safe,error):
    async def scenario():
        calls=[]
        async def op(c):
            calls.append(c); raise error()
        with pytest.raises(error):
            await FallbackExecutor().execute([FallbackCandidate(n,frozenset()) for n in ['a','b']],op,required_capabilities=set(),authorized=lambda c:True,healthy=lambda c:True,safe_to_repeat=safe)
        assert len(calls)==1
    run(scenario())


def test_attempt_budget():
    async def scenario():
        async def op(c): raise TimeoutError()
        with pytest.raises(FallbackExhaustedError):
            await FallbackExecutor(FallbackPolicy(max_attempts=1)).execute([FallbackCandidate('a',frozenset())],op,required_capabilities=set(),authorized=lambda c:True,healthy=lambda c:True,safe_to_repeat=True)
    run(scenario())


def test_deadline():
    async def scenario():
        async def op(c): await asyncio.sleep(1)
        with pytest.raises(TimeoutError):
            await FallbackExecutor(FallbackPolicy(timeout_seconds=.01)).execute([FallbackCandidate('a',frozenset())],op,required_capabilities=set(),authorized=lambda c:True,healthy=lambda c:True)
    run(scenario())


def invoke(manager, op, **overrides):
    args=dict(scope='user1',key='key1',operation_name='send',payload={'x':1},operation=op)
    args.update(overrides)
    return manager.execute(**args)


def test_cached_result_and_scope():
    async def scenario():
        m=IdempotencyManager(InMemoryIdempotencyStore()); calls=[]
        async def op(key): calls.append(key); return {'ok':True}
        result=await invoke(m,op); result['ok']=False
        assert await invoke(m,op)=={'ok':True}
        await invoke(m,op,scope='user2')
        assert calls==['key1','key1']
    run(scenario())


def test_conflict():
    async def scenario():
        m=IdempotencyManager(InMemoryIdempotencyStore())
        async def op(key): return None
        await invoke(m,op)
        with pytest.raises(IdempotencyConflictError): await invoke(m,op,payload={'x':2})
    run(scenario())


def test_unknown_outcome():
    async def scenario():
        m=IdempotencyManager(InMemoryIdempotencyStore())
        async def op(key): raise TimeoutError()
        with pytest.raises(TimeoutError): await invoke(m,op)
        with pytest.raises(UnknownOutcomeError): await invoke(m,op)
    run(scenario())


def test_concurrent_duplicate_and_cancellation():
    async def scenario():
        m=IdempotencyManager(InMemoryIdempotencyStore()); started=asyncio.Event()
        async def op(key): started.set(); await asyncio.Event().wait()
        task=asyncio.create_task(invoke(m,op)); await started.wait()
        with pytest.raises(OperationInProgressError): await invoke(m,op)
        task.cancel()
        with pytest.raises(asyncio.CancelledError): await task
        with pytest.raises(UnknownOutcomeError): await invoke(m,op)
    run(scenario())
