import asyncio
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock

from personal_ai_assistant.evaluation.benchmark_usage import BenchmarkUsage, UsageCountingClient


class BenchmarkUsageTests(unittest.IsolatedAsyncioTestCase):
    async def test_counts_all_returned_tokens_and_cache(self):
        response = SimpleNamespace(usage=SimpleNamespace(input_tokens=10, output_tokens=5,
                                  cache_creation_input_tokens=3, cache_read_input_tokens=7))
        client = SimpleNamespace(messages=SimpleNamespace(create=AsyncMock(return_value=response)))
        wrapper = UsageCountingClient(client)
        before = wrapper.snapshot()
        self.assertIs(await wrapper.messages.create(model='test'), response)
        await wrapper.messages.create(model='test')
        self.assertEqual(wrapper.snapshot().since(before), BenchmarkUsage(2, 0, 0, 20, 10, 6, 14))

    async def test_missing_usage_not_reported_as_free(self):
        client = SimpleNamespace(messages=SimpleNamespace(create=AsyncMock(return_value=SimpleNamespace())))
        wrapper = UsageCountingClient(client)
        await wrapper.messages.create()
        self.assertEqual(wrapper.snapshot().responses_without_usage, 1)

    async def test_failure_preserves_exception(self):
        client = SimpleNamespace(messages=SimpleNamespace(create=AsyncMock(side_effect=RuntimeError('failure'))))
        wrapper = UsageCountingClient(client)
        with self.assertRaisesRegex(RuntimeError, 'failure'):
            await wrapper.messages.create()
        self.assertEqual(wrapper.snapshot().calls_failed, 1)

    async def test_cancellation_propagates(self):
        client = SimpleNamespace(messages=SimpleNamespace(create=AsyncMock(side_effect=asyncio.CancelledError())))
        wrapper = UsageCountingClient(client)
        with self.assertRaises(asyncio.CancelledError):
            await wrapper.messages.create()
        self.assertEqual(wrapper.snapshot().calls_failed, 1)
