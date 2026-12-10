import json
import httpx
import pytest
from personal_ai_assistant.capstone.ollama_provider import OllamaProvider
from personal_ai_assistant.capstone.ollama_config import OllamaConfig
from personal_ai_assistant.capstone.models import Message, Role
from personal_ai_assistant.capstone.exceptions import ProviderError, ProviderRateLimitError, ProviderServerError, ProviderAuthenticationError, ProviderConnectionError

MESSAGES = [Message(Role.SYSTEM,'System'), Message(Role.USER,'Hello')]

def response(content='Hello', **extra):
    return {'model':'llama3.1:8b','message':{'role':'assistant','content':content},'done':True,'done_reason':'stop', **extra}

@pytest.mark.asyncio
async def test_generate():
    def handler(request):
        payload = json.loads(request.content)
        assert request.url.path == '/api/chat'
        assert payload['messages'] == [{'role':'system','content':'System'},{'role':'user','content':'Hello'}]
        assert payload['options']['num_ctx'] == 4096
        return httpx.Response(200,json=response())
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await OllamaProvider(client).generate(MESSAGES)
        assert result.message.content == 'Hello'
        assert result.model_name == 'llama3.1:8b'

@pytest.mark.asyncio
@pytest.mark.parametrize('status,cls',[(401,ProviderAuthenticationError),(403,ProviderAuthenticationError),(429,ProviderRateLimitError),(500,ProviderServerError),(404,ProviderError),(302,ProviderError)])
async def test_status(status,cls):
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r:httpx.Response(status))) as client:
        with pytest.raises(cls):
            await OllamaProvider(client).generate(MESSAGES)

@pytest.mark.asyncio
@pytest.mark.parametrize('data',[{},response(done=False),response(done_reason='length'),response(message={}),response(model=None),{'error':'secret'}])
async def test_invalid(data):
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r:httpx.Response(200,json=data))) as client:
        with pytest.raises(ProviderError):
            await OllamaProvider(client).generate(MESSAGES)

@pytest.mark.asyncio
async def test_connection():
    def handler(request):
        raise httpx.ConnectError('private details',request=request)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(ProviderConnectionError,match='Ollama connection'):
            await OllamaProvider(client).generate(MESSAGES)

@pytest.mark.parametrize('kwargs',[{'max_concurrency':0},{'max_waiting':-1},{'generation_timeout':float('nan')},{'base_url':'http://user:pass@localhost'},{'max_output_tokens':4096}])
def test_config(kwargs):
    with pytest.raises(ValueError):
        OllamaConfig(**kwargs)

@pytest.mark.asyncio
async def test_generation_deadline_and_recovery():
    import asyncio
    calls=0
    async def handler(request):
        nonlocal calls
        calls+=1
        if calls==1: await asyncio.sleep(1)
        return httpx.Response(200,json=response())
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider=OllamaProvider(client,OllamaConfig(generation_timeout=.01,max_waiting=0))
        with pytest.raises(ProviderConnectionError): await provider.generate(MESSAGES)
        assert (await provider.generate(MESSAGES)).message.content=='Hello'
