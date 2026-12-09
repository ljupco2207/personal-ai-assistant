"""Run Alembic upgrade before starting this local, single-worker demo."""
import os
from examples.api_demo import DemoProvider
from personal_ai_assistant.api.app import create_app
from personal_ai_assistant.api.authentication import JWTVerifier
from personal_ai_assistant.api.database import Database
from personal_ai_assistant.api.persistent_session_manager import PersistentSessionManager
from personal_ai_assistant.capstone.service import AssistantService
from personal_ai_assistant.capstone.logging_config import configure_logging

configure_logging()
secret = os.environ['ASSISTANT_JWT_SECRET']
database = Database(os.environ.get('ASSISTANT_DATABASE_URL', 'sqlite+aiosqlite:///assistant.db'))
manager = PersistentSessionManager(database, lambda storage: AssistantService(DemoProvider(), storage))
app = create_app(verifier=JWTVerifier(secret, 'assistant-dev', 'assistant-api'), session_manager=manager)
