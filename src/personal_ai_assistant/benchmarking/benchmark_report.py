from dataclasses import asdict, dataclass
from statistics import median, mean
from .benchmark_metrics import RequestMetrics, percentile, rate


@dataclass(frozen=True)
class BenchmarkReport:
    scenario: str
    concurrency: int
    wall_seconds: float
    results: tuple[RequestMetrics, ...]

    def summary(self):
        good = [r for r in self.results if r.error is None]
        latencies = [r.latency for r in good]
        first = [r.first_content for r in good if r.first_content is not None]
        return dict(scenario=self.scenario, concurrency=self.concurrency,
                    requests=len(self.results), succeeded=len(good), failed=len(self.results)-len(good),
                    success_rate=len(good)/len(self.results) if self.results else None,
                    wall_seconds=self.wall_seconds, p50_seconds=median(latencies) if latencies else None,
                    p95_seconds=percentile(latencies,95),
                    mean_seconds=mean(latencies) if latencies else None,
                    p99_seconds=percentile(latencies,99),
                    requests_per_second=rate(len(self.results), self.wall_seconds),
                    successful_requests_per_second=rate(len(good), self.wall_seconds), median_first_content_seconds=median(first) if first else None,
                    aggregate_tokens_per_second=rate(sum(r.output_tokens for r in good), self.wall_seconds))

    def to_dict(self):
        return {'summary': self.summary(), 'requests': [dict(asdict(r), generation_rate=r.generation_rate, prefill_rate=r.prefill_rate, approximate_tpot=r.approximate_tpot) for r in self.results]}
