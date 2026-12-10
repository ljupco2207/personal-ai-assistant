import asyncio
import argparse
import os
from contextlib import AsyncExitStack
from decimal import Decimal
import httpx
from personal_ai_assistant.capstone.ollama_provider import OllamaProvider
from personal_ai_assistant.capstone.ollama_config import OllamaConfig
from personal_ai_assistant.capstone.logging_config import configure_logging
from personal_ai_assistant.memory.context_budget import ContextBudget
from personal_ai_assistant.routing import ModelBinding, ModelProfile, ModelLocation, ModelRegistry, HybridModelRouter, RoutingRequirements, PrivacyLevel
from personal_ai_assistant.multi_agent import AgentConfig, AgentRole, AgentRegistry, SpecializedAgent, AgentDelegator, RuleBasedRouter, HybridAgentRouter, WorkflowExecutor, WorkflowPlan, WorkflowTask, ModelCandidate, ModelPricing
from personal_ai_assistant.multi_agent.agent_model_policy import AgentModelPolicy
from personal_ai_assistant.multi_agent.hybrid_execution_engine import HybridExecutionEngine
from personal_ai_assistant.multi_agent.provider_agent_router import ProviderAgentRouter

async def main(cloud):
    configure_logging()
    async with AsyncExitStack() as stack:
        client = await stack.enter_async_context(httpx.AsyncClient(timeout=120, trust_env=False))
        cfg = OllamaConfig()
        caps = frozenset({'text','streaming','structured','tools'})
        bindings = [ModelBinding(ModelProfile(ModelCandidate(cfg.model,caps,.5,ModelPricing(Decimal(0),Decimal(0))),ModelLocation.LOCAL,ContextBudget(cfg.context_window,cfg.max_output_tokens,256)),OllamaProvider(client,cfg))]
        allowed = frozenset()
        if cloud:
            from anthropic import AsyncAnthropic
            from personal_ai_assistant.capstone.anthropic_provider import AnthropicProvider
            sdk = await stack.enter_async_context(AsyncAnthropic(api_key=os.environ['ANTHROPIC_API_KEY'], max_retries=0))
            model = 'claude-haiku-4-5'
            bindings.append(ModelBinding(ModelProfile(ModelCandidate(model,caps,.9,ModelPricing(Decimal(1),Decimal(5))),ModelLocation.CLOUD,ContextBudget(32000,1024,256)),AnthropicProvider(sdk,model)))
            allowed = frozenset({model})
        router = HybridModelRouter(ModelRegistry(bindings))
        registry = AgentRegistry()
        privacy = PrivacyLevel.PUBLIC if cloud else PrivacyLevel.PRIVATE
        base = AgentModelPolicy(RoutingRequirements(privacy,allowed,.4))
        breakers = {}
        for name,role in [('research',AgentRole.RESEARCH),('coding',AgentRole.CODING)]:
            config = AgentConfig(name,role,'hybrid','You are an AI engineering mentor. Answer concisely.')
            policy = AgentModelPolicy(RoutingRequirements(privacy,allowed,.8 if cloud and name=='coding' else .4))
            registry.register(SpecializedAgent(HybridExecutionEngine(router,policy,config,breakers=breakers),config))
        executor = WorkflowExecutor(AgentDelegator(registry,HybridAgentRouter(RuleBasedRouter(),ProviderAgentRouter(router,base))))
        plan = WorkflowPlan((WorkflowTask('research','Explain retrieval-augmented generation briefly.'),WorkflowTask('coding','Write code for a Python function that adds two numbers.',('research',))))
        result = await executor.run(plan,eligible_names=frozenset({'research','coding'}),privacy=privacy.value)
        print(result)
        if result.status.value != 'completed':
            raise SystemExit(1)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cloud',action='store_true',help='Authorize cloud for fixed public demo; incurs charges')
    asyncio.run(main(parser.parse_args().cloud))
