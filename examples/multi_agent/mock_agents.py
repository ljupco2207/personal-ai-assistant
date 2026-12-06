"""Deterministic provider substitute; no network or credentials."""
import asyncio
from personal_ai_assistant.multi_agent import AgentConfig, AgentRole, AgentRegistry, SpecializedAgent, AgentDelegator, RuleBasedRouter

class MockEngine:
    def __init__(self, output):
        self.output = output
    async def run(self, user_message, conversation=None):
        await asyncio.sleep(.01)
        return self.output

def registry():
    result = AgentRegistry()
    for role, output in [(AgentRole.RESEARCH, 'API requirements'), (AgentRole.CODING, 'Implementation'), (AgentRole.REVIEW, 'Review complete')]:
        result.register(SpecializedAgent(MockEngine(output), AgentConfig(role.value, role, 'offline', role.value)))
    return result

def delegator():
    return AgentDelegator(registry(), RuleBasedRouter())

ELIGIBLE = frozenset({'research', 'coding', 'review'})
