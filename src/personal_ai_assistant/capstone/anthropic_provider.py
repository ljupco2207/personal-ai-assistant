import anthropic
from anthropic import AsyncAnthropic
from collections.abc import AsyncIterator
from pydantic import ValidationError

from .models import Message, Role, AssistantResponse
from .exceptions import (
    ProviderError,
    ProviderAuthenticationError,
    ProviderRateLimitError,
    ProviderConnectionError,
    ProviderServerError,
)
from .protocols import T


class AnthropicProvider:
    def __init__(
        self,
        client: AsyncAnthropic,
        model: str = "claude-haiku-4-5",
    ):
        self.client = client
        self.model = model

    @staticmethod
    def _prepare_request(messages: list[Message]) -> dict:
        system_messages = [
            m.content for m in messages if m.role == Role.SYSTEM
        ]

        conversation = [
            {"role": m.role.value, "content": m.content}
            for m in messages
            if m.role != Role.SYSTEM
        ]

        request = {"messages": conversation}

        if system_messages:
            request["system"] = "\n\n".join(system_messages)

        return request

    async def _create(self, request: dict):
        try:
            return await self.client.messages.create(**request)

        except anthropic.AuthenticationError as error:
            raise ProviderAuthenticationError(
                "Invalid Anthropic API credentials"
            ) from error

        except anthropic.RateLimitError as error:
            raise ProviderRateLimitError(
                "Anthropic API rate limit exceeded"
            ) from error

        except anthropic.APITimeoutError as error:
            raise ProviderConnectionError(
                "Anthropic API request timed out"
            ) from error

        except anthropic.APIConnectionError as error:
            raise ProviderConnectionError(
                "Unable to connect to Anthropic"
            ) from error

        except anthropic.InternalServerError as error:
            raise ProviderServerError(
                "Anthropic server is temporarily unavailable"
            ) from error

        except anthropic.APIStatusError as error:
            raise ProviderError(
                f"Anthropic API returned HTTP {error.status_code}"
            ) from error

    async def generate(
        self,
        messages: list[Message],
    ) -> AssistantResponse:
        request = {
            "model": self.model,
            "max_tokens": 1024,
            **self._prepare_request(messages),
        }

        response = await self._create(request)

        content = "\n".join(
            block.text
            for block in response.content
            if block.type == "text"
        )

        return AssistantResponse(
            message=Message(
                role=Role.ASSISTANT,
                content=content,
            ),
            model_name=response.model,
        )

    async def stream(
        self,
        messages: list[Message],
    ) -> AsyncIterator[str]:
        request = {
            "model": self.model,
            "max_tokens": 1024,
            **self._prepare_request(messages),
        }

        try:
            async with self.client.messages.stream(**request) as stream:
                async for text in stream.text_stream:
                    yield text

        except anthropic.AuthenticationError as error:
            raise ProviderAuthenticationError(
                "Invalid Anthropic API credentials"
            ) from error

        except anthropic.RateLimitError as error:
            raise ProviderRateLimitError(
                "Anthropic API rate limit exceeded"
            ) from error

        except anthropic.APITimeoutError as error:
            raise ProviderConnectionError(
                "Anthropic API request timed out"
            ) from error

        except anthropic.APIConnectionError as error:
            raise ProviderConnectionError(
                "Unable to connect to Anthropic"
            ) from error

        except anthropic.InternalServerError as error:
            raise ProviderServerError(
                "Anthropic server is temporarily unavailable"
            ) from error

        except anthropic.APIStatusError as error:
            raise ProviderError(
                f"Anthropic API returned HTTP {error.status_code}"
            ) from error

    async def generate_structured(
        self,
        messages: list[Message],
        response_model: type[T],
    ) -> T:
        request = {
            "model": self.model,
            "max_tokens": 1024,
            **self._prepare_request(messages),
            "output_config": {
                "format": {
                    "type": "json_schema",
                    "schema": response_model.model_json_schema(),
                }
            },
        }

        response = await self._create(request)

        stop_reason = getattr(response, "stop_reason", None)

        if stop_reason != "end_turn":
            raise ProviderError(
                f"Structured generation did not complete: {stop_reason}"
            )

        try:
            blocks = response.content

            raw_json = next(
                block.text
                for block in blocks
                if hasattr(block, "text")
            )

            return response_model.model_validate_json(raw_json)

        except (
            ValidationError,
            StopIteration,
            AttributeError,
            TypeError,
            ValueError,
        ) as error:
            raise ProviderError(
                "Claude returned an invalid structured response"
            ) from error

    async def generate_with_tools(self, messages, tools):
        from .tool_call_models import ToolCall, ToolMessage, ToolGenerationResponse
        history, systems, pending, seen = [], [], {}, set()
        for message in messages:
            if pending and message.role != 'tool':
                raise ProviderError('Missing tool results')
            if message.role == 'system':
                systems.append(message.content)
                continue
            if message.role == 'tool':
                if pending.pop(message.tool_call_id, None) != message.tool_name:
                    raise ProviderError('Unmatched tool result')
                block = {'type': 'tool_result', 'tool_use_id': message.tool_call_id, 'content': message.content}
                if history and history[-1]['role'] == 'user':
                    history[-1]['content'].append(block)
                else:
                    history.append({'role': 'user', 'content': [block]})
                continue
            blocks = [{'type': 'text', 'text': message.content}] if message.content else []
            for call in message.tool_calls:
                if call.id in seen:
                    raise ProviderError('Duplicate tool call ID')
                seen.add(call.id)
                pending[call.id] = call.name
                blocks.append({'type': 'tool_use', 'id': call.id, 'name': call.name, 'input': call.arguments})
            history.append({'role': message.role, 'content': blocks})
        if pending:
            raise ProviderError('Missing tool results')
        request = {'model': self.model, 'max_tokens': 1024, 'messages': history, 'tools': tools}
        if systems:
            request['system'] = '\n\n'.join(systems)
        response = await self._create(request)
        try:
            calls, texts = [], []
            for block in response.content:
                if block.type == 'text':
                    texts.append(block.text)
                elif block.type == 'tool_use':
                    call = ToolCall(id=block.id, name=block.name, arguments=block.input)
                    if call.id in seen:
                        raise ValueError('Duplicate call')
                    seen.add(call.id)
                    calls.append(call)
                else:
                    raise ValueError('Unsupported block')
            reason = response.stop_reason
            if reason != ('tool_use' if calls else 'end_turn'):
                raise ValueError('Incomplete response')
            return ToolGenerationResponse(message=ToolMessage(role='assistant', content='\n'.join(texts), tool_calls=calls), model_name=response.model, finish_reason='tool_calls' if calls else 'stop')
        except (ValueError, TypeError, AttributeError) as error:
            raise ProviderError('Invalid Anthropic tool response') from error
