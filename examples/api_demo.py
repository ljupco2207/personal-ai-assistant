"""Local authenticated demo. No external provider calls or tools."""
import asyncio
import os
from personal_ai_assistant.api.authentication import JWTVerifier

from personal_ai_assistant.api.app import create_app
from personal_ai_assistant.capstone.models import AssistantResponse, Message, Role
from personal_ai_assistant.capstone.service import AssistantService


class DemoProvider:
    async def generate(self, messages):
        return AssistantResponse(Message(Role.ASSISTANT, f"Echo: {messages[-1].content}"), "demo")

    async def stream(self, messages):
        for chunk in ["Echo: ", messages[-1].content]:
            await asyncio.sleep(0.3)
            yield chunk


class RequestStorage:
    def __init__(self):
        self.messages = []

    async def load(self):
        return list(self.messages)

    async def save(self, messages):
        self.messages = list(messages)


secret = os.environ.get("ASSISTANT_JWT_SECRET")
app = create_app(lambda: AssistantService(DemoProvider(), RequestStorage()),
                 verifier=JWTVerifier(secret, "assistant-dev", "assistant-api") if secret else None)
