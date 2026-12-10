from dataclasses import dataclass
from math import ceil


def percentile(values, p):
    if not 0 < p <= 100:
        raise ValueError('Invalid percentile')
    return sorted(values)[ceil(len(values) * p / 100)-1] if values else None


def rate(tokens, seconds):
    return tokens / seconds if seconds > 0 else None


@dataclass(frozen=True)
class RequestMetrics:
    latency: float
    first_content: float | None = None
    last_content: float | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    load_seconds: float = 0
    prefill_seconds: float = 0
    decode_seconds: float = 0
    error: str | None = None

    @property
    def generation_rate(self):
        return rate(self.output_tokens, self.decode_seconds)

    @property
    def prefill_rate(self):
        return rate(self.input_tokens, self.prefill_seconds)

    @property
    def approximate_tpot(self):
        if self.output_tokens > 1 and self.first_content is not None and self.last_content is not None:
            return (self.last_content - self.first_content) / (self.output_tokens - 1)
        return None
