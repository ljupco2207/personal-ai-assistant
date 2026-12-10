import asyncio
import json
import httpx
import pytest
from personal_ai_assistant.benchmarking.benchmark_config import BenchmarkConfig
from personal_ai_assistant.benchmarking.ollama_benchmark_client import OllamaBenchmarkClient


@pytest.mark.asyncio
@pytest.mark.parametrize('body,status,expected', [
    ('{"response":"Hi","done":false}\n'+json.dumps(dict(done=True,prompt_eval_count=5,eval_count=2,load_duration=0,prompt_eval_duration=100000000,eval_duration=200000000)),200,None),
    ('{"response":"Hi"}',200,'ValueError'),
    ('bad json',200,'JSONDecodeError'),
    ('{"error":"failure"}',200,'ValueError'),
    ('',503,'HTTPStatusError'),
    ('{"done":true}',200,'KeyError'),
])
async def test_stream(body,status,expected):
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _:httpx.Response(status,text=body))) as http:
        result=await OllamaBenchmarkClient(BenchmarkConfig(),http).measure('test')
        assert result.error==expected
        if expected is None:
            assert result.output_tokens==2
            assert result.generation_rate==10
            assert result.first_content is not None


@pytest.mark.asyncio
async def test_timeout():
    async def handler(request):
        await asyncio.sleep(1)
        return httpx.Response(200)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        result=await OllamaBenchmarkClient(BenchmarkConfig(timeout=.01),http).measure('test')
        assert result.error=='TimeoutError'
