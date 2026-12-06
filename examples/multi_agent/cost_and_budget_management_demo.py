"""Cost and budget management: offline demonstration."""
import asyncio
from personal_ai_assistant.multi_agent import ModelPricing, ModelCandidate, ModelRouter, ModelRequirements, BudgetManager, Usage, CostTracker, CacheManager
from decimal import Decimal as D

async def main():
    pricing = ModelPricing(D(2),D(8))
    model = ModelCandidate('offline',frozenset({'text'}),.95,pricing)
    selected = ModelRouter([model]).select(ModelRequirements(frozenset({'text'}),.9,5000,1500))
    manager = BudgetManager(Usage(D('.10'),10000,3000,2))
    key = await manager.reserve(Usage(D('.03'),5000,1500))
    usage = CostTracker().record(selected.pricing,5000,1500)
    await manager.reconcile(key,usage)
    cache = CacheManager(10)
    cache.set('request:v1','result','demo-user',60,eligible=True)
    assert cache.get('request:v1','other-user') is None
    print('Model:', selected.name, 'Cost:', manager.spent.cost)

if __name__ == "__main__":
    asyncio.run(main())
