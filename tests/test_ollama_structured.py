import json
import httpx
import pytest
from personal_ai_assistant.capstone.ollama_provider import OllamaProvider
from personal_ai_assistant.capstone.structured_models import IntentResult
from personal_ai_assistant.capstone.models import Message, Role
from personal_ai_assistant.capstone.exceptions import ProviderError

@pytest.mark.asyncio
@pytest.mark.parametrize('content,reason,valid',[('{"intent":"general","task":"hello","date":null}','stop',True),('invalid','stop',False),('{"intent":"shopping","task":"hello","date":null}','stop',False),('{"intent":"general","task":"hello","date":null}','length',False)])
async def test_structured(content,reason,valid):
    def handler(r):
        assert json.loads(r.content)['format']==IntentResult.model_json_schema()
        return httpx.Response(200,json={'model':'llama3.1:8b','message':{'role':'assistant','content':content},'done':True,'done_reason':reason})
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider=OllamaProvider(client)
        if valid:
            assert (await provider.generate_structured([Message(Role.USER,'hello')],IntentResult)).intent=='general'
        else:
            with pytest.raises(ProviderError):
                await provider.generate_structured([Message(Role.USER,'hello')],IntentResult)
