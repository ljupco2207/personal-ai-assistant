import asyncio
from decimal import Decimal as D
import pytest
from personal_ai_assistant.multi_agent.evaluation import *
from personal_ai_assistant.multi_agent.quality_gates import QualityGate
from personal_ai_assistant.multi_agent.observability import *
from personal_ai_assistant.multi_agent.diagnostics import *
from personal_ai_assistant.multi_agent.optimization import *



def test_cost():
    tracker = CostTracker(); usage = tracker.record(ModelPricing(D(2),D(8)),5000,1500)
    assert usage.cost == D('.022') and tracker.total == usage


@pytest.mark.asyncio
async def test_budget_concurrent():
    manager = BudgetManager(Usage(D('.10'),100,100,2)); estimate = Usage(D('.08'),10,10)
    results = await asyncio.gather(manager.reserve(estimate),manager.reserve(estimate),return_exceptions=True)
    assert sum(isinstance(r,BudgetExceeded) for r in results)==1
    await manager.reconcile(next(r for r in results if isinstance(r,str)))
    assert manager.spent == estimate


@pytest.mark.asyncio
async def test_budget_overrun():
    manager = BudgetManager(Usage(D('.10'),100,100,2)); key = await manager.reserve(Usage(D('.08'),10,10))
    with pytest.raises(BudgetExceeded): await manager.reconcile(key,Usage(D('.11'),10,10))
    assert manager.spent.cost == D('.11')


@pytest.mark.asyncio
async def test_budget_release():
    manager = BudgetManager(Usage(D('.10'),100,100,1)); estimate = Usage(D('.10'),10,10)
    await manager.release_unstarted(await manager.reserve(estimate))
    await manager.reserve(estimate)


def test_router():
    cheap = ModelCandidate('cheap',frozenset({'text'}),.95,ModelPricing(D(1),D(1)))
    strong = ModelCandidate('strong',frozenset({'text','tools'}),.99,ModelPricing(D(2),D(2)))
    router = ModelRouter([strong,cheap])
    assert router.select(ModelRequirements(frozenset({'text'}),.9,10,10)) == cheap
    assert router.select(ModelRequirements(frozenset({'tools'}),.9,10,10)) == strong
    with pytest.raises(LookupError): router.select(ModelRequirements(frozenset({'vision'}),.9,10,10))


def test_cache():
    now=[0]; cache=CacheManager(1,lambda:now[0]); value={'x':1}
    cache.set('k',value,'a',2); assert cache.get('k','a') is None
    cache.set('k',value,'a',2,eligible=True); value['x']=2
    assert cache.get('k','a')=={'x':1} and cache.get('k','b') is None
    now[0]=2; assert cache.get('k','a') is None

