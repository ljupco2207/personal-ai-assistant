"""Single-worker local inference API. Run database migrations first."""
import os
from decimal import Decimal
from contextlib import asynccontextmanager
import httpx
from personal_ai_assistant.api.app import create_app
from personal_ai_assistant.api.application_api import ApplicationAPI
from personal_ai_assistant.api.authentication import JWTVerifier
from personal_ai_assistant.api.database import Database
from personal_ai_assistant.api.persistent_session_manager import PersistentSessionManager
from personal_ai_assistant.application import build_application
from personal_ai_assistant.capstone.service import AssistantService
from personal_ai_assistant.capstone.ollama_config import OllamaConfig
from personal_ai_assistant.capstone.ollama_provider import OllamaProvider
from personal_ai_assistant.capstone.logging_config import configure_logging
from personal_ai_assistant.routing import ModelBinding, ModelProfile, ModelLocation
from personal_ai_assistant.multi_agent.optimization import ModelCandidate, ModelPricing
from personal_ai_assistant.memory.context_budget import ContextBudget
from personal_ai_assistant.multi_agent.persistence import SQLiteStore

configure_logging()
config = OllamaConfig(base_url=os.environ.get('OLLAMA_BASE_URL', 'http://localhost:11434'))
client = httpx.AsyncClient(timeout=150, trust_env=False)
provider = OllamaProvider(client, config)
binding = ModelBinding(ModelProfile(ModelCandidate(config.model, frozenset({'text','streaming','tools','structured'}), .5,
    ModelPricing(Decimal(0), Decimal(0))), ModelLocation.LOCAL, ContextBudget(config.context_window, config.max_output_tokens, 256)), provider)
database = Database(os.environ.get('ASSISTANT_DATABASE_URL', 'sqlite+aiosqlite:///assistant.db'))
manager = PersistentSessionManager(database, lambda storage: AssistantService(provider, storage))
application = build_application([binding], {}, workflow_store=SQLiteStore(os.environ.get('ASSISTANT_WORKFLOW_DB', 'workflows.db')))
app = create_app(verifier=JWTVerifier(os.environ['ASSISTANT_JWT_SECRET'], 'assistant-dev', 'assistant-api'),
                 session_manager=manager, application_api=ApplicationAPI(application))
original_lifespan = app.router.lifespan_context

@asynccontextmanager
async def lifespan(app):
    try:
        async with original_lifespan(app):
            yield
    finally:
        await client.aclose()

app.router.lifespan_context = lifespan
