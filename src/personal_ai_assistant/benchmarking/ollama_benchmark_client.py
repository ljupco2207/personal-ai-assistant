import asyncio
import json
import time
import httpx
from .benchmark_config import BenchmarkConfig
from .benchmark_metrics import RequestMetrics


class OllamaBenchmarkClient:
    def __init__(self, config: BenchmarkConfig, client: httpx.AsyncClient):
        self.config = config
        self.client = client

    async def unload(self):
        response = await self.client.post(self.config.base_url + '/api/generate', json={'model': self.config.model, 'keep_alive': 0, 'stream': False})
        response.raise_for_status()
        if response.json().get('done') is not True:
            raise RuntimeError('Unload not acknowledged')
        response = await self.client.get(self.config.base_url + '/api/ps')
        response.raise_for_status()
        if any(self.config.model in (m.get('name'), m.get('model')) for m in response.json()['models']):
            raise RuntimeError('Model remains resident')

    async def measure(self, prompt: str) -> RequestMetrics:
        start = time.perf_counter()
        first = last = None
        try:
            async with asyncio.timeout(self.config.timeout):
                async with self.client.stream('POST', self.config.base_url + '/api/generate', json=self.config.payload(prompt)) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line.strip():
                            continue
                        event = json.loads(line)
                        if not isinstance(event, dict) or 'error' in event:
                            raise ValueError('Invalid stream event')
                        if event.get('response'):
                            last = time.perf_counter() - start
                            if first is None:
                                first = last
                        if event.get('done') is True:
                            keys = ('prompt_eval_count', 'eval_count', 'load_duration', 'prompt_eval_duration', 'eval_duration')
                            values = [event[k] for k in keys]
                            if any(type(v) is not int or v < 0 for v in values):
                                raise ValueError('Invalid server metrics')
                            if first is None or values[1] == 0:
                                raise ValueError('Empty generation')
                            return RequestMetrics(time.perf_counter()-start, first, last, values[0], values[1], *(v/1e9 for v in values[2:]))
                    raise ValueError('Incomplete stream')
        except (TimeoutError, httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            return RequestMetrics(time.perf_counter()-start, first, last, error=type(exc).__name__)
