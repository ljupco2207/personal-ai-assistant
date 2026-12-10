import json
import httpx
import pytest
from personal_ai_assistant.capstone.ollama_provider import OllamaProvider
from personal_ai_assistant.capstone.exceptions import ProviderError
from personal_ai_assistant.capstone.models import Message, Role
from personal_ai_assistant.capstone.ollama_config import OllamaConfig

M=[Message(Role.USER,'Hello')]
def chunk(text,done=False):
    return json.dumps({'model':'llama3.1:8b','message':{'role':'assistant','content':text},'done':done,'done_reason':'stop' if done else None})+'\n'

@pytest.mark.asyncio
async def test_stream():
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r:httpx.Response(200,text=chunk('Hello')+chunk(' ')+chunk('world')+chunk('',True)))) as client:
        assert [c async for c in OllamaProvider(client).stream(M)] == ['Hello',' ','world']

@pytest.mark.asyncio
@pytest.mark.parametrize('tail',['','bad json\n','{"error":"secret"}\n'])
async def test_incomplete(tail):
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r:httpx.Response(200,text=chunk('partial')+tail))) as client:
        with pytest.raises(ProviderError):
            async for _ in OllamaProvider(client).stream(M): pass

@pytest.mark.asyncio
async def test_close_releases_permit():
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r:httpx.Response(200,text=chunk('a')+chunk('',True)))) as client:
        provider=OllamaProvider(client,OllamaConfig(max_waiting=0))
        stream=provider.stream(M)
        assert await anext(stream)=='a'
        await stream.aclose()
        assert [c async for c in provider.stream(M)]==['a']

@pytest.mark.asyncio
async def test_service_does_not_save_incomplete_stream(tmp_path):
    from personal_ai_assistant.capstone.service import AssistantService
    from personal_ai_assistant.capstone.storage import JSONConversationStorage
    storage = JSONConversationStorage(tmp_path/'history.json')
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r:httpx.Response(200,text=chunk('partial')))) as client:
        service=AssistantService(OllamaProvider(client),storage)
        with pytest.raises(ProviderError):
            async for _ in service.stream_message('Hello'): pass
        assert await storage.load()==[]
