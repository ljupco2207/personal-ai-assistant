from ..capstone.exceptions import ProviderError
from ..multi_agent.optimization import ModelRouter, ModelRequirements
from ..memory.estimated_token_counter import EstimatedTokenCounter
from .routing_policy import authorized

class NoEligibleModelError(ProviderError):
    pass

class HybridModelRouter:
    def __init__(self, registry, *, token_counter=None, healthy=None):
        self.registry = registry
        self.counter = token_counter or EstimatedTokenCounter()
        self.healthy = healthy or (lambda binding: True)

    def rank(self, messages, requirements, capability, *, schema=None, tool_history=None):
        count = self.counter.count_messages([{'role': m.role.value, 'content': m.content} for m in messages])
        if tool_history is not None:
            count += self.counter.count_value(tool_history)
        if schema is not None:
            count += self.counter.count_value(schema)
        needed = requirements.capabilities | frozenset((capability,))
        remaining = []
        for binding in self.registry.bindings:
            p = binding.profile
            if (authorized(p, requirements) and needed <= p.candidate.capabilities
                    and p.candidate.quality >= requirements.minimum_quality
                    and count <= p.budget.max_input_tokens and self.healthy(binding)):
                remaining.append(binding)
        if not remaining:
            raise NoEligibleModelError('No eligible model for routing requirements')
        ranked = []
        while remaining:
            # Existing selector assumes a common output reservation. Group by budget.
            winners = []
            for output in {b.profile.budget.reserved_output_tokens for b in remaining}:
                group = [b for b in remaining if b.profile.budget.reserved_output_tokens == output]
                req = ModelRequirements(needed, requirements.minimum_quality, count, output)
                selected = ModelRouter(b.profile.candidate for b in group).select(req)
                binding = next(b for b in group if b.profile.candidate.name == selected.name)
                winners.append((selected.pricing.calculate_cost(count, output), selected.name, binding))
            winner = min(winners, key=lambda item: item[:2])[2]
            ranked.append(winner)
            remaining.remove(winner)
        return tuple(ranked)
