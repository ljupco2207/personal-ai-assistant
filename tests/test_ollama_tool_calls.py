import json
import httpx
import pytest
from personal_ai_assistant.capstone.ollama_provider import OllamaProvider
from personal_ai_assistant.capstone.tool_call_models import ToolMessage
from personal_ai_assistant.capstone.exceptions import ProviderError

@pytest.mark.asyncio
async def test_tool_roundtrip():
    def handler(r):
        payload=json.loads(r.content)
        if payload['messages'][-1]['role']=='tool':
            assert payload['messages'][-1]['tool_name']=='multiply'
            message={'role':'assistant','content':'6000'}
        else:
            assert payload['tools'][0]['function']['parameters']=={'type':'object'}
            message={'role':'assistant','content':'','tool_calls':[{'function':{'name':'multiply','arguments':{'a':125,'b':48}}}]}
        return httpx.Response(200,json={'model':'llama3.1:8b','message':message,'done':True,'done_reason':'stop'})
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider=OllamaProvider(client)
        history=[ToolMessage(role='user',content='multiply')]
        result=await provider.generate_with_tools(history,[{'name':'multiply','input_schema':{'type':'object'}}])
        call=result.message.tool_calls[0]
        assert call.arguments=={'a':125,'b':48}
        with pytest.raises(ProviderError):
            await provider.generate_with_tools(history+[result.message],[])
        history.extend([result.message,ToolMessage(role='tool',tool_call_id=call.id,tool_name=call.name,content='6000')])
        assert (await provider.generate_with_tools(history,[])).message.content=='6000'
