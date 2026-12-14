import argparse
import asyncio
from decimal import Decimal
from tempfile import TemporaryDirectory
from pathlib import Path
from uuid import uuid4
import httpx
from personal_ai_assistant.application import (build_application, ScopedSession, ApplicationRequest, ExecutionContext, ExecutionMode)
from personal_ai_assistant.capstone.storage import JSONConversationStorage
from personal_ai_assistant.capstone.ollama_provider import OllamaProvider
from personal_ai_assistant.capstone.ollama_config import OllamaConfig
from personal_ai_assistant.routing import ModelBinding, ModelProfile, ModelLocation
from personal_ai_assistant.multi_agent.optimization import ModelCandidate, ModelPricing
from personal_ai_assistant.memory.context_budget import ContextBudget
from personal_ai_assistant.rag.document import DocumentChunk
from personal_ai_assistant.rag.vector_store import SearchResult

class DemoRetriever:
    def retrieve(self, query, k=5):
        return [SearchResult(DocumentChunk('chunk','doc','architecture.txt','The assistant uses local Ollama inference and privacy-aware model routing.',0,15),1.0)]

async def main(mode):
    with TemporaryDirectory() as directory:
        async with httpx.AsyncClient(timeout=120, trust_env=False) as client:
            cfg = OllamaConfig()
            binding = ModelBinding(ModelProfile(ModelCandidate(cfg.model, frozenset({'text','structured','streaming'}), .5, ModelPricing(Decimal(0),Decimal(0))), ModelLocation.LOCAL, ContextBudget(cfg.context_window,cfg.max_output_tokens,256)), OllamaProvider(client,cfg))
            app = build_application([binding], {'demo': ScopedSession('demo-user', JSONConversationStorage(Path(directory)/'history.json'), DemoRetriever())})
            prompt = {ExecutionMode.CHAT:'Explain dependency injection briefly.', ExecutionMode.KNOWLEDGE:'Which local inference runtime does the assistant use?', ExecutionMode.AGENT:'Explain retrieval-augmented generation briefly.'}[mode]
            result = await app.execute(ApplicationRequest(prompt,'demo',mode), ExecutionContext(uuid4().hex,'demo-user',asyncio.get_running_loop().time()+150))
            print(result)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=[m.value for m in ExecutionMode], default='chat')
    asyncio.run(main(ExecutionMode(parser.parse_args().mode)))
