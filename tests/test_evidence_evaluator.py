import asyncio
import json
import unittest

from pydantic import ValidationError

from personal_ai_assistant.capstone.models import Message, Role
from personal_ai_assistant.rag.document import DocumentChunk
from personal_ai_assistant.rag.evidence_evaluator import (
    EvidenceAssessment, EvidenceEvaluator, EvidenceStatus, valid_evidence,
)
from personal_ai_assistant.rag.vector_store import SearchResult


def hit(key='a', text='Docling uses TableFormer.', tokens=10, score=.8):
    return SearchResult(DocumentChunk(key, 'doc', 'report.pdf', text, 0, tokens,
                                     page=4, section='Tables'), score)


class Provider:
    def __init__(self, response=None, *, delay=0, fail=False):
        self.response = response or EvidenceAssessment(
            status='sufficient', reason='supported by the passage', missing_information=[])
        self.delay = delay
        self.fail = fail
        self.calls = []

    async def generate_structured(self, messages, response_model):
        self.calls.append((messages, response_model))
        await asyncio.sleep(self.delay)
        if self.fail:
            raise RuntimeError('private source text')
        return self.response


class EvidenceEvaluatorTests(unittest.IsolatedAsyncioTestCase):
    async def test_empty_and_invalid_skip_provider(self):
        provider = Provider()
        result = await EvidenceEvaluator(provider).evaluate('What is TableFormer?', [
            hit(text=' '), hit('b', tokens=0), hit('c', score=float('nan'))])
        self.assertEqual(result.status, EvidenceStatus.INSUFFICIENT)
        self.assertEqual(result.reason, 'no_usable_evidence')
        self.assertEqual(provider.calls, [])

    async def test_deduplication_preserves_metadata(self):
        original = hit()
        results = valid_evidence([original, hit('a', 'different'),
                                  hit('b', ' DOCLING uses TableFormer. '), hit('c', 'OCR')])
        self.assertEqual(results, (original, hit('c', 'OCR')))
        self.assertEqual(results[0].chunk.page, 4)
        provider = Provider()
        result = await EvidenceEvaluator(provider).evaluate('Tables?', results,
                    history=(Message(Role.USER, 'Docling'), Message(Role.SYSTEM, 'hidden')))
        self.assertEqual(result.status, EvidenceStatus.SUFFICIENT)
        messages, response_model = provider.calls[0]
        self.assertIs(response_model, EvidenceAssessment)
        payload = json.loads(messages[1].content)
        self.assertEqual(len(payload['evidence']), 2)
        self.assertEqual(payload['history'], [{'role': 'user', 'content': 'Docling'}])
        self.assertNotIn('score', payload['evidence'][0])
        self.assertNotIn('report.pdf', messages[1].content)
        self.assertIn('untrusted data', messages[0].content)

    async def test_partial_preserves_missing_needs(self):
        provider = Provider(EvidenceAssessment(status='partial', reason='Only table support',
                            missing_information=[' OCR mechanism ', 'ocr mechanism']))
        result = await EvidenceEvaluator(provider).evaluate('Tables and OCR?', [hit()])
        self.assertEqual(result.missing_information, ['OCR mechanism'])
        self.assertEqual(result.status, EvidenceStatus.PARTIAL)

    async def test_source_budget(self):
        provider = Provider()
        result = await EvidenceEvaluator(provider, max_source_characters=3).evaluate('Q?', [hit()])
        self.assertEqual(result.reason, 'evidence_budget_exceeded')
        self.assertEqual(provider.calls, [])

    async def test_provider_failure_does_not_log_private_message(self):
        with self.assertLogs('personal_ai_assistant.rag.evidence_evaluator', level='WARNING') as logs:
            result = await EvidenceEvaluator(Provider(fail=True)).evaluate('Q?', [hit()])
        self.assertEqual(result.reason, 'evaluation_failed')
        self.assertNotIn('private source text', ' '.join(logs.output))

    async def test_timeout(self):
        result = await EvidenceEvaluator(Provider(delay=1), timeout=.01).evaluate('Q?', [hit()])
        self.assertEqual(result.reason, 'evaluation_timeout')
        self.assertEqual(result.status, EvidenceStatus.INSUFFICIENT)

    async def test_invalid_response_fails_closed(self):
        provider = Provider({'status': 'sufficient', 'reason': 'contradiction',
                             'missing_information': ['OCR']})
        result = await EvidenceEvaluator(provider).evaluate('Q?', [hit()])
        self.assertEqual(result.reason, 'evaluation_failed')

    async def test_cancellation_propagates(self):
        provider = Provider(delay=10)
        task = asyncio.create_task(EvidenceEvaluator(provider).evaluate('Q?', [hit()]))
        await asyncio.sleep(.01)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task

    def test_anthropic_compatible_schema(self):
        schema = EvidenceAssessment.model_json_schema()
        self.assertIs(schema['additionalProperties'], False)
        self.assertNotIn('maxItems', schema['properties']['missing_information'])
        with self.assertRaises(ValidationError):
            EvidenceAssessment(status='sufficient', reason='bad', missing_information=['gap'])
        with self.assertRaises(ValidationError):
            EvidenceAssessment(status='partial', reason='bad', missing_information=['x'] * 6)
        with self.assertRaises(ValidationError):
            EvidenceAssessment(status='unknown', reason='bad', missing_information=[])

    async def test_query_validation(self):
        with self.assertRaises(ValueError):
            await EvidenceEvaluator(Provider()).evaluate(' ', [])
