from dataclasses import dataclass
from decimal import Decimal
import asyncio
from uuid import uuid4
from time import monotonic
from collections import OrderedDict
from copy import deepcopy
import math

@dataclass(frozen=True)
class ModelPricing:
    input_per_million: Decimal
    output_per_million: Decimal
    def __post_init__(self):
        for value in (self.input_per_million,self.output_per_million):
            if not value.is_finite() or value < 0: raise ValueError('Invalid price')
    def calculate_cost(self, input_tokens, output_tokens):
        if any(type(n) is not int or n < 0 for n in (input_tokens,output_tokens)): raise ValueError('Invalid tokens')
        return (input_tokens*self.input_per_million+output_tokens*self.output_per_million)/Decimal(1000000)

@dataclass(frozen=True)
class Usage:
    cost: Decimal
    input_tokens: int
    output_tokens: int
    calls: int = 1
    def __post_init__(self):
        if not self.cost.is_finite() or self.cost < 0 or any(type(n) is not int or n < 0 for n in (self.input_tokens,self.output_tokens,self.calls)):
            raise ValueError('Invalid usage')
    def __add__(self, other):
        return Usage(self.cost+other.cost,self.input_tokens+other.input_tokens,self.output_tokens+other.output_tokens,self.calls+other.calls)
    def fits(self, limit):
        return self.cost<=limit.cost and self.input_tokens<=limit.input_tokens and self.output_tokens<=limit.output_tokens and self.calls<=limit.calls

ZERO = Usage(Decimal(0),0,0,0)
class BudgetExceeded(RuntimeError): pass

class BudgetManager:
    def __init__(self, limit: Usage):
        self.limit = limit
        self.spent = ZERO
        self._pending = {}
        self._lock = asyncio.Lock()
    async def reserve(self, estimate: Usage):
        async with self._lock:
            total = self.spent + estimate
            for pending in self._pending.values(): total += pending
            if not total.fits(self.limit): raise BudgetExceeded('Insufficient budget')
            key = uuid4().hex
            self._pending[key] = estimate
            return key
    async def reconcile(self, reservation_id, actual: Usage | None = None):
        async with self._lock:
            estimate = self._pending.pop(reservation_id)
            self.spent += estimate if actual is None else actual
            total = self.spent
            for pending in self._pending.values(): total += pending
            if not total.fits(self.limit): raise BudgetExceeded('Actual usage exceeded budget; usage recorded')
    async def release_unstarted(self, reservation_id):
        async with self._lock: self._pending.pop(reservation_id)

class CostTracker:
    def __init__(self): self.total = ZERO
    def record(self, pricing, input_tokens, output_tokens):
        usage = Usage(pricing.calculate_cost(input_tokens,output_tokens),input_tokens,output_tokens)
        self.total += usage
        return usage

@dataclass(frozen=True)
class ModelCandidate:
    name: str
    capabilities: frozenset[str]
    quality: float
    pricing: ModelPricing
    def __post_init__(self):
        if not math.isfinite(self.quality) or not 0 <= self.quality <= 1: raise ValueError('Invalid quality')

@dataclass(frozen=True)
class ModelRequirements:
    capabilities: frozenset[str]
    minimum_quality: float
    input_tokens: int
    output_tokens: int
    def __post_init__(self):
        if not math.isfinite(self.minimum_quality) or not 0 <= self.minimum_quality <= 1: raise ValueError('Invalid quality threshold')
        if any(type(n) is not int or n < 0 for n in (self.input_tokens,self.output_tokens)): raise ValueError('Invalid tokens')

class ModelRouter:
    def __init__(self, candidates): self.candidates = tuple(candidates)
    def select(self, requirements):
        eligible = [c for c in self.candidates if requirements.capabilities <= c.capabilities and c.quality >= requirements.minimum_quality]
        if not eligible: raise LookupError('No eligible model')
        return min(eligible,key=lambda c:(c.pricing.calculate_cost(requirements.input_tokens,requirements.output_tokens),c.name))

class CacheManager:
    def __init__(self, capacity=128, clock=monotonic):
        if capacity < 1: raise ValueError('Invalid capacity')
        self.capacity,self.clock,self._data = capacity,clock,OrderedDict()
    def get(self, key, scope):
        if not scope: raise ValueError('Scope required')
        k = (scope,key)
        item = self._data.get(k)
        if item is None: return None
        expires,value = item
        if self.clock() >= expires:
            del self._data[k]; return None
        self._data.move_to_end(k)
        return deepcopy(value)
    def set(self,key,value,scope,ttl_seconds,*,eligible=False):
        if not scope or not math.isfinite(ttl_seconds) or ttl_seconds <= 0: raise ValueError('Invalid cache policy')
        if not eligible: return
        k = (scope,key)
        self._data[k] = (self.clock()+ttl_seconds,deepcopy(value))
        self._data.move_to_end(k)
        while len(self._data)>self.capacity: self._data.popitem(last=False)
