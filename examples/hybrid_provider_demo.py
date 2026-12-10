"""Live local inference, with optional explicitly authorized cloud inference."""
import argparse
import asyncio
import os
from decimal import Decimal
import httpx
from personal_ai_assistant.routing import (ModelBinding, ModelProfile, ModelLocation, ModelRegistry, HybridModelRouter, HybridProvider, RoutingRequirements, PrivacyLevel)
from personal_ai_assistant.multi_agent.optimization import ModelCandidate, ModelPricing
from personal_ai_assistant.memory.context_budget import ContextBudget
from personal_ai_assistant.capstone.ollama_provider import OllamaProvider
from personal_ai_assistant.capstone.ollama_config import OllamaConfig
from personal_ai_assistant.capstone.models import Message, Role
from personal_ai_assistant.capstone.logging_config import configure_logging

async def main(cloud):
    configure_logging()
    async with httpx.AsyncClient(timeout=120, trust_env=False) as client:
        config = OllamaConfig()
        capabilities = frozenset({'text','streaming','structured'})
        local = ModelBinding(ModelProfile(ModelCandidate(config.model,capabilities,.5,ModelPricing(Decimal(0),Decimal(0))),ModelLocation.LOCAL,ContextBudget(config.context_window,config.max_output_tokens,256)),OllamaProvider(client,config))
        bindings = [local]
        requirements = RoutingRequirements()
        if cloud:
            from anthropic import AsyncAnthropic
            from personal_ai_assistant.capstone.anthropic_provider import AnthropicProvider
            async with AsyncAnthropic(api_key=os.environ['ANTHROPIC_API_KEY']) as sdk:
                model = 'claude-haiku-4-5'
                # Illustrative quality and pricing; not measured or current quotes.
                bindings.append(ModelBinding(ModelProfile(ModelCandidate(model,capabilities,.9,ModelPricing(Decimal(1),Decimal(5))),ModelLocation.CLOUD,ContextBudget(32000,1024,256)),AnthropicProvider(sdk,model)))
                requirements = RoutingRequirements(PrivacyLevel.PUBLIC,frozenset({model}),.8)
                await run(bindings,requirements)
        else:
            await run(bindings,requirements)

async def run(bindings, requirements):
    provider = HybridProvider(HybridModelRouter(ModelRegistry(bindings)),requirements)
    messages = [Message(Role.SYSTEM,'You are an AI engineering mentor.'),Message(Role.USER,'Explain Retrieval-Augmented Generation in 50 words.')]
    response = await provider.generate(messages)
    print('Selected model:',response.model_name)
    print(response.message.content)
    print('Streaming:')
    async for chunk in provider.stream(messages):
        print(chunk,end='',flush=True)
    print()

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cloud',action='store_true',help='Authorize cloud processing of this fixed public demo prompt; incurs API charges')
    asyncio.run(main(parser.parse_args().cloud))
