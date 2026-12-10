import asyncio
import time
from .benchmark_report import BenchmarkReport


class BenchmarkRunner:
    def __init__(self, client):
        self.client = client

    async def run(self, scenario, prompt, repetitions=5, concurrency=1):
        if not 1 <= repetitions <= 100 or not 1 <= concurrency <= 4:
            raise ValueError('Invalid workload limits')
        start = time.perf_counter()
        results = []
        for offset in range(0, repetitions, concurrency):
            results.extend(await asyncio.gather(*(self.client.measure(prompt) for _ in range(min(concurrency, repetitions-offset)))))
        return BenchmarkReport(scenario, concurrency, time.perf_counter()-start, tuple(results))
