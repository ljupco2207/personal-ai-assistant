from .models import Message, Role, AssistantResponse
from .protocols import LLMProvider, ConversationStorage
from .exceptions import ProviderError
from collections.abc import AsyncIterator


class AssistantService:
    def __init__(
        self,
        provider: LLMProvider,
        storage: ConversationStorage,
        system_prompt: str | None = None,
    ):
        self.provider = provider
        self.storage = storage
        self.system_prompt = system_prompt

    async def send_message(self, content: str) -> AssistantResponse:
        if not content.strip():
            raise ValueError("Message cannot be empty")

        history = await self.storage.load()

        user_message = Message(
            role=Role.USER,
            content=content
        )

        messages = [*history, user_message]

        messages = [*history, user_message]

        provider_messages = messages

        if self.system_prompt:
            provider_messages = [
                Message(
                    role=Role.SYSTEM,
                    content=self.system_prompt,
                ),
                *messages,
            ]

        try: 
            response = await self.provider.generate(provider_messages)
        except ProviderError:
            raise

        except Exception as error:
            raise ProviderError(
                "LLM generation failed"
            ) from error

        await self.storage.save([
            *messages,
            response.message
        ])

        return response

    
    async def stream_message(
        self,
        content: str,
    ) -> AsyncIterator[str]:

        if not content.strip():
            raise ValueError("Message cannot be empty")

        history = await self.storage.load()

        user_message = Message(
            role=Role.USER,
            content=content,
        )

        messages = [*history, user_message]

        provider_messages = messages
        if self.system_prompt:
            provider_messages = [Message(Role.SYSTEM, self.system_prompt), *messages]

        chunks: list[str] = []

        try:
            upstream = self.provider.stream(provider_messages)
            try:
                async for chunk in upstream:
                    chunks.append(chunk)
                    yield chunk
            finally:
                close = getattr(upstream, "aclose", None)
                if close is not None:
                    await close()

        except ProviderError:
            raise

        except Exception as error:
            raise ProviderError(
                "LLM streaming failed"
            ) from error

        assistant_message = Message(
            role=Role.ASSISTANT,
            content="".join(chunks),
        )

        await self.storage.save([
            *messages,
            assistant_message,
        ])
