"""Benchmark-local accounting of returned Anthropic usage; no global instrumentation."""
from dataclasses import dataclass, fields


@dataclass(frozen=True)
class BenchmarkUsage:
    calls_started: int = 0
    calls_failed: int = 0
    responses_without_usage: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0

    def since(self, earlier: 'BenchmarkUsage') -> 'BenchmarkUsage':
        values = {field.name: getattr(self, field.name) - getattr(earlier, field.name)
                  for field in fields(self)}
        if any(value < 0 for value in values.values()):
            raise ValueError('Usage counters must not decrease')
        return BenchmarkUsage(**values)


class UsageCountingClient:
    """Wrap the client used only in benchmarks; record usage for every completed SDK call.

    Anthropic reports cache reads and writes separately from ordinary input.
    Failed calls may be billed but may not return usage. SDK retry attempts
    are not visible as individual calls here.
    """
    def __init__(self, client):
        self._client = client
        self.messages = self
        self._values = {field.name: 0 for field in fields(BenchmarkUsage)}

    def snapshot(self) -> BenchmarkUsage:
        return BenchmarkUsage(**self._values)

    async def create(self, **kwargs):
        self._values['calls_started'] += 1
        try:
            response = await self._client.messages.create(**kwargs)
        except BaseException:
            self._values['calls_failed'] += 1
            raise
        usage = getattr(response, 'usage', None)
        if usage is None:
            self._values['responses_without_usage'] += 1
        else:
            values = {name: getattr(usage, name, None) for name in ('input_tokens', 'output_tokens')}
            values.update({name: getattr(usage, name, 0) or 0 for name in (
                'cache_creation_input_tokens', 'cache_read_input_tokens')})
            if any(type(value) is not int or value < 0 for value in values.values()):
                self._values['responses_without_usage'] += 1
            else:
                for name, value in values.items():
                    self._values[name] += value
        return response
