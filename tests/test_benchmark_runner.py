import asyncio
import pytest
from personal_ai_assistant.benchmarking.benchmark_metrics import RequestMetrics
from personal_ai_assistant.benchmarking.benchmark_runner import BenchmarkRunner
from personal_ai_assistant.benchmarking.benchmark_report import BenchmarkReport


@pytest.mark.asyncio
async def test_bounded_concurrency():
    class Client:
        active=peak=0
        async def measure(self,prompt):
            self.active+=1
            self.peak=max(self.peak,self.active)
            await asyncio.sleep(.001)
            self.active-=1
            return RequestMetrics(1,output_tokens=10)
    client=Client()
    report=await BenchmarkRunner(client).run('test','x',5,2)
    assert client.peak==2
    assert report.summary()['succeeded']==5
    assert len(report.to_dict()['requests'])==5


def test_failures_excluded_from_latency():
    report=BenchmarkReport('test',1,4,(RequestMetrics(1,output_tokens=10),RequestMetrics(3,error='TimeoutError')))
    assert report.summary()['p95_seconds']==1
    assert report.summary()['success_rate']==.5
    assert report.summary()['aggregate_tokens_per_second']==2.5


@pytest.mark.asyncio
async def test_invalid_concurrency():
    with pytest.raises(ValueError):
        await BenchmarkRunner(None).run('test','x',5,5)
