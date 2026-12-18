import unittest

from personal_ai_assistant.evaluation.docling_benchmark import build_docling_benchmark
from personal_ai_assistant.evaluation.document_benchmark import (
    DocumentBenchmark, DocumentBenchmarkCase, EvidenceLabel,
)
from personal_ai_assistant.rag.document import DocumentChunk, DocumentProvenance


def chunk(key, page, text, *, document_id='doc', provenance=(), embedding_text=None):
    return DocumentChunk(key, document_id, 'report.pdf', text, 0, 10, page=page,
                         provenance=provenance, embedding_text=embedding_text)


class DocumentBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.label = EvidenceLabel(3, 3, ('TableFormer', 'vision transformer'))
        self.case = DocumentBenchmarkCase('Question?', 'factual', 'Expected', (self.label,))

    def test_child_and_parent_map_to_same_unit(self):
        child = chunk('child', 3, 'TableFormer is a vision-transformer.')
        parent = chunk('parent', 3, 'Background context. TABLEFORMER is a vision transformer. Extra detail.')
        self.assertEqual(self.case.evidence_id(child, 'doc'), 'page:3')
        self.assertEqual(self.case.evidence_id(parent, 'doc'), 'page:3')

    def test_same_page_unrelated_text_gets_no_credit(self):
        self.assertEqual(self.case.evidence_id(chunk('a', 3, 'OCR'), 'doc'), 'unlabeled:a')

    def test_wrong_page_gets_no_credit(self):
        self.assertEqual(self.case.evidence_id(chunk('a', 2, 'TableFormer vision transformer'), 'doc'), 'unlabeled:a')

    def test_embedding_context_is_not_source_evidence(self):
        hit = chunk('a', 3, 'Some evidence', embedding_text='TableFormer vision transformer')
        self.assertFalse(self.label.matches(hit))

    def test_provenance_allows_cross_page_chunk(self):
        hit = chunk('a', 2, 'TableFormer vision transformer',
                    provenance=(DocumentProvenance(3, 0, 10, 10, 0, 'BOTTOMLEFT'),))
        self.assertEqual(self.case.evidence_id(hit, 'doc'), 'page:3')

    def test_corpus_scope(self):
        hit = chunk('a', 3, 'TableFormer vision transformer', document_id='other')
        self.assertEqual(self.case.evidence_id(hit, 'doc'), 'other:a')

    def test_multiple_page_match_uses_physical_order_not_grade(self):
        case = DocumentBenchmarkCase('Q', 'factual', 'A',
                 (EvidenceLabel(4, 3, ('table',)), EvidenceLabel(3, 1, ('table',))))
        hit = chunk('a', 3, 'table', provenance=(DocumentProvenance(4, 0, 10, 10, 0, 'BOTTOMLEFT'),))
        self.assertEqual(case.evidence_id(hit, 'doc'), 'page:3')

    def test_missing_labels_keep_ground_truth(self):
        benchmark = DocumentBenchmark('b', (self.case,))
        missing = benchmark.missing_labels([chunk('a', 3, 'irrelevant')], 'doc')
        self.assertEqual(missing, {'Question?': ('page:3',)})
        self.assertEqual(self.case.sample.relevance, {'page:3': 3})
        self.assertEqual(benchmark.missing_labels([chunk('a', 3, 'TableFormer vision transformer')], 'doc'), {})

    def test_case_validation(self):
        for labels, answer in [((self.label, self.label), 'A'), ((self.label,), None), ((), 'A')]:
            with self.subTest(labels=labels, answer=answer):
                with self.assertRaises(ValueError):
                    DocumentBenchmarkCase('Question?', 'factual', answer, labels)
        with self.assertRaises(ValueError):
            EvidenceLabel(0, 3, ('a',))

    def test_docling_dataset_balanced_smoke_subset(self):
        benchmark = build_docling_benchmark()
        self.assertEqual(len(benchmark.cases), 15)
        self.assertEqual(len(benchmark.dataset.answerable_samples), 12)
        self.assertEqual(len(benchmark.dataset.unanswerable_samples), 3)
        self.assertTrue(benchmark.limited(5).dataset.unanswerable_samples)
        self.assertEqual(len(benchmark.limited(5).cases), 5)
        with self.assertRaises(ValueError):
            benchmark.limited(0)
