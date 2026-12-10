import asyncio
import json
from contextlib import asynccontextmanager
from time import perf_counter
from uuid import uuid4
from collections.abc import AsyncIterator
import httpx
from pydantic import ValidationError
from .models import Message, Role, AssistantResponse
from .protocols import T
from .exceptions import (ProviderError, ProviderAuthenticationError, ProviderRateLimitError,
                         ProviderConnectionError, ProviderServerError)
from .ollama_config import OllamaConfig
from .inference_limiter import InferenceLimiter
from .tool_call_models import ToolCall, ToolMessage, ToolGenerationResponse
from .observability import log_event


class OllamaProvider:
    """Native Ollama adapter. Caller owns HTTP client and shared limiter."""

    def __init__(self, client: httpx.AsyncClient, config: OllamaConfig | None = None,
                 limiter: InferenceLimiter | None = None):
        self.client = client
        self.config = config or OllamaConfig()
        self.model = self.config.model
        self.limiter = limiter or InferenceLimiter(self.config.max_concurrency, self.config.max_waiting)

    def _payload(self, messages, stream=False):
        return {'model': self.model, 'messages': messages, 'stream': stream,
                'keep_alive': self.config.keep_alive,
                'options': {'num_ctx': self.config.context_window,
                            'num_predict': self.config.max_output_tokens,
                            'temperature': self.config.temperature}}

    @staticmethod
    def _messages(messages: list[Message]):
        return [{'role': m.role.value, 'content': m.content} for m in messages]

    @staticmethod
    def _status(response):
        status = response.status_code
        if 200 <= status < 300:
            return
        cls = (ProviderAuthenticationError if status in (401, 403) else
               ProviderRateLimitError if status == 429 else
               ProviderServerError if status >= 500 else ProviderError)
        raise cls(f'Ollama returned HTTP {status}')

    @staticmethod
    def _parse(raw):
        try:
            data = json.loads(raw)
        except (ValueError, UnicodeError) as error:
            raise ProviderError('Invalid Ollama JSON') from error
        if not isinstance(data, dict) or 'error' in data:
            raise ProviderError('Invalid or failed Ollama response')
        if type(data.get('done')) is not bool:
            raise ProviderError('Missing Ollama completion flag')
        return data

    @staticmethod
    def _message(data):
        message = data.get('message')
        if not isinstance(message, dict) or message.get('role') != 'assistant' or not isinstance(message.get('content'), str):
            raise ProviderError('Invalid Ollama assistant message')
        return message

    @staticmethod
    def _complete(data):
        if data.get('done') is not True or data.get('done_reason') != 'stop':
            raise ProviderError('Ollama generation did not complete normally')
        if not isinstance(data.get('model'), str) or not data['model']:
            raise ProviderError('Missing Ollama model identity')

    def _telemetry(self, data, queue_ms, start):
        fields = {'provider': 'ollama', 'model': self.model, 'queue_wait_ms': queue_ms,
                  'duration_ms': (perf_counter() - start) * 1000}
        for source, target, divisor in [('prompt_eval_count','input_tokens',1), ('eval_count','output_tokens',1),
                                        ('load_duration','load_duration_ms',1e6), ('prompt_eval_duration','prefill_duration_ms',1e6),
                                        ('eval_duration','decode_duration_ms',1e6)]:
            value = data.get(source)
            if type(value) is int and value >= 0:
                fields[target] = value / divisor if divisor != 1 else value
        if fields.get('decode_duration_ms', 0) > 0 and 'output_tokens' in fields:
            fields['generation_tokens_per_second'] = fields['output_tokens'] * 1000 / fields['decode_duration_ms']
        log_event('local_inference_completed', **fields)

    @asynccontextmanager
    async def _admission(self):
        try:
            async with self.limiter.acquire(self.config.queue_timeout) as wait:
                yield wait
        except asyncio.CancelledError:
            log_event('local_inference_cancelled', provider='ollama', model=self.model)
            raise
        except httpx.RequestError as error:
            log_event('local_inference_failed', provider='ollama', model=self.model, error_code=type(error).__name__)
            raise ProviderConnectionError('Ollama connection failed or timed out') from error
        except TimeoutError as error:
            log_event(
                'local_inference_failed',
                provider='ollama',
                model=self.model,
                error_code=type(error).__name__,
            )
            raise ProviderConnectionError(
                'Ollama generation deadline exceeded'
            ) from error
        except ProviderError as error:
            log_event('local_inference_failed', provider='ollama', model=self.model, error_code=type(error).__name__)
            raise

    async def _request(self, payload):
        start = perf_counter()
        async with self._admission() as wait:
            async with asyncio.timeout(self.config.generation_timeout):
                response = await self.client.post(self.config.base_url + '/api/chat', json=payload, follow_redirects=False)
                self._status(response)
                data = self._parse(response.content)
                self._complete(data)
                self._message(data)
                self._telemetry(data, wait, start)
                return data

    async def generate(self, messages: list[Message]) -> AssistantResponse:
        data = await self._request(self._payload(self._messages(messages)))
        message = self._message(data)
        if message.get('tool_calls'):
            raise ProviderError('Unexpected tool call in text generation')
        return AssistantResponse(Message(Role.ASSISTANT, message['content']), data['model'])

    async def generate_structured(self, messages: list[Message], response_model: type[T]) -> T:
        payload = self._payload(self._messages(messages))
        payload['format'] = response_model.model_json_schema()
        data = await self._request(payload)
        message = self._message(data)
        if message.get('tool_calls'):
            raise ProviderError('Unexpected tool call in structured generation')
        try:
            return response_model.model_validate_json(message['content'])
        except ValidationError as error:
            raise ProviderError('Invalid Ollama structured response') from error

    async def stream(self, messages: list[Message]) -> AsyncIterator[str]:
        start = perf_counter()
        async with self._admission() as wait:
            # Per-read absolute deadline avoids leaving an asyncio timeout active across yield.
            deadline = asyncio.get_running_loop().time() + self.config.generation_timeout
            from contextlib import AsyncExitStack
            async with AsyncExitStack() as stack:
                async with asyncio.timeout_at(deadline):
                    response = await stack.enter_async_context(self.client.stream('POST', self.config.base_url + '/api/chat', json=self._payload(self._messages(messages), True), follow_redirects=False))
                    self._status(response)
                lines = response.aiter_lines()
                while True:
                    try:
                        async with asyncio.timeout_at(deadline):
                            line = await anext(lines)
                    except StopAsyncIteration:
                        raise ProviderError('Ollama stream ended before completion') from None
                    if not line.strip():
                        continue
                    data = self._parse(line)
                    message = self._message(data)
                    if message.get('tool_calls'):
                        raise ProviderError('Unexpected tool call in text stream')
                    if data['done']:
                        self._complete(data)
                    if message['content']:
                        yield message['content']
                    if data['done']:
                        self._telemetry(data, wait, start)
                        return

    async def generate_with_tools(self, messages: list[ToolMessage], tools: list[dict]) -> ToolGenerationResponse:
        history = []
        pending = {}
        seen = set()
        for message in messages:
            item = {'role': message.role, 'content': message.content}
            if pending and message.role != 'tool':
                raise ProviderError('Missing tool results')
            if message.tool_calls:
                item['tool_calls'] = []
                for call in message.tool_calls:
                    if call.id in seen:
                        raise ProviderError('Duplicate tool call ID')
                    seen.add(call.id)
                    pending[call.id] = call.name
                    item['tool_calls'].append({'function': {'name': call.name, 'arguments': call.arguments}})
            if message.role == 'tool':
                if pending.pop(message.tool_call_id, None) != message.tool_name:
                    raise ProviderError('Unmatched tool result')
                item['tool_name'] = message.tool_name
            history.append(item)
        if pending:
            raise ProviderError('Missing tool results')
        payload = self._payload(history)
        try:
            payload['tools'] = [{'type':'function','function': {'name': t['name'], 'description': t.get('description',''), 'parameters': t['input_schema']}} for t in tools]
        except (KeyError, TypeError) as error:
            raise ProviderError('Invalid tool definition') from error
        data = await self._request(payload)
        message = self._message(data)
        calls = []
        try:
            raw_calls = message.get('tool_calls', [])
            if not isinstance(raw_calls, list):
                raise ValueError('Invalid tool calls')
            for raw in raw_calls:
                function = raw['function']
                call = ToolCall(id=raw.get('id') or uuid4().hex, name=function['name'], arguments=function['arguments'])
                if call.id in seen:
                    raise ValueError('Duplicate tool call ID')
                seen.add(call.id)
                calls.append(call)
        except (KeyError, TypeError, AttributeError, ValueError) as error:
            raise ProviderError('Invalid Ollama tool call') from error
        return ToolGenerationResponse(message=ToolMessage(role='assistant', content=message['content'], tool_calls=calls), model_name=data['model'], finish_reason='tool_calls' if calls else 'stop')
