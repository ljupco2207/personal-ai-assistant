import httpx
import pytest
from personal_ai_assistant.benchmarking.api_benchmark import benchmark

@pytest.mark.asyncio
@pytest.mark.parametrize('terminal',['done','error','missing'])
async def test_benchmark_stream(terminal):
    created=[]; deleted=[]
    def handler(request):
        if request.url.path=='/sessions':
            created.append(str(len(created)))
            return httpx.Response(201,json={'session_id':created[-1]})
        if request.method=='DELETE':
            deleted.append(request.url.path.split('/')[-1]); return httpx.Response(204)
        text='event: delta\ndata: {"text":"hello"}\n\n'
        if terminal!='missing': text+=f'event: {terminal}\ndata: {{"status":"completed"}}\n\n'
        return httpx.Response(200,text=text)
    async with httpx.AsyncClient(base_url='http://test',transport=httpx.MockTransport(handler)) as client:
        report=await benchmark(client,'hello',2,2)
    assert report['attempts']==4 and created==deleted
    assert report['successes']==(4 if terminal=='done' else 0)
    assert (report['first_delta_p95_seconds'] is not None)==(terminal=='done')
