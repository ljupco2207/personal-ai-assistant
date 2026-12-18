"""Compare routing decisions with live structured classification."""
import asyncio
from time import perf_counter
from anthropic import AsyncAnthropic
from dotenv import load_dotenv
from personal_ai_assistant.capstone.anthropic_provider import AnthropicProvider
from personal_ai_assistant.capstone.models import Message, Role
from personal_ai_assistant.rag.adaptive_query_router import AdaptiveQueryRouter
from personal_ai_assistant.rag.query_transformation import QueryStrategy


async def main():
    load_dotenv()
    async with AsyncAnthropic() as client:
        router = AdaptiveQueryRouter(AnthropicProvider(client))
        for query, history, override in [
            ('What is Docling?', (), None),
            ('How does it recognize tables?', (Message(Role.USER, 'Tell me about Docling'),), None),
            ('Give me an overview of Docling', (), None),
            ('Compare OCR and table recognition', (), None),
            ('PDF table extraction terminology', (), None),
            ('What is Docling?', (), QueryStrategy.HYDE),
        ]:
            start = perf_counter()
            decision = await router.route(query, history=history, strategy=override)
            print(f'{query}\n  {decision.strategy.value} | {decision.source.value} | {decision.reason} | {(perf_counter()-start)*1000:.1f} ms')


if __name__ == '__main__':
    asyncio.run(main())
