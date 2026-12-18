"""Sample index preparation never mutates an unknown existing index."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from personal_ai_assistant.evaluation import sample_index as indexer


class FakeStore:
    def __init__(self):
        self.ids = set()

    def get_chunk_ids(self):
        return self.ids.copy()

    def count(self):
        return len(self.ids)

    def upsert(self, chunks, vectors):
        self.ids.update(c.chunk_id for c in chunks)


class SampleIndexTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.document = Path(temp.name) / "docling-report.pdf"
        self.index = Path(temp.name) / "docling-query-index"
        self.sample = {"sha256": "a" * 64}
        verify = patch.object(indexer, "verify_sample_document", side_effect=lambda path: self.sample.copy())
        verify.start()
        self.addCleanup(verify.stop)
        self.embedding = SimpleNamespace(model_id=indexer.EMBEDDING_MODEL, embed=Mock(return_value=[[1.0], [2.0]]))
        self.chunks = [SimpleNamespace(chunk_id="a", text="plain", embedding_text="heading plain"),
                       SimpleNamespace(chunk_id="b", text="second", embedding_text=None)]
        self.load = Mock(return_value=self.chunks)
        self.store = FakeStore()
        self.open = Mock(return_value=self.store)

    def prepare(self):
        return indexer.prepare_sample_index(self.document, self.index, self.embedding, self.load, self.open)

    def test_create_and_verify_without_reembedding(self):
        self.assertEqual(self.prepare(), (2, True))
        self.embedding.embed.assert_called_once_with(["heading plain", "second"])
        self.assertEqual(self.prepare(), (2, False))
        self.load.assert_called_once_with(self.document)
        self.assertEqual(indexer.verify_sample_index(self.index, self.document)["chunk_ids"], ["a", "b"])

    def test_existing_unknown_index_never_opened(self):
        self.index.mkdir()
        sentinel = self.index / "keep.db"
        sentinel.write_text("application data")
        with self.assertRaisesRegex(ValueError, "not ready"):
            self.prepare()
        self.open.assert_not_called()
        self.assertEqual(sentinel.read_text(), "application data")

    def test_stale_document_detected_before_opening_index(self):
        self.prepare()
        self.open.reset_mock()
        self.sample["sha256"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "stale"):
            self.prepare()
        self.open.assert_not_called()

    def test_index_mismatch_not_silently_repaired(self):
        self.prepare()
        self.store.ids.add("unexpected")
        with self.assertRaisesRegex(ValueError, "differ"):
            self.prepare()
        self.assertIn("unexpected", self.store.ids)

    def test_empty_or_duplicate_chunks_do_not_create_index(self):
        for chunks in ([], [self.chunks[0], self.chunks[0]]):
            with self.subTest(chunks=chunks):
                self.load.return_value = chunks
                with self.assertRaisesRegex(ValueError, "unique"):
                    self.prepare()
                self.assertFalse(self.index.exists())

    def test_interrupted_index_not_marked_ready(self):
        self.open.side_effect = RuntimeError("interrupted")
        with self.assertRaises(RuntimeError):
            self.prepare()
        self.assertFalse((self.index / indexer.MANIFEST).exists())
        with self.assertRaisesRegex(ValueError, "not ready"):
            indexer.verify_sample_index(self.index, self.document)

    def test_change_during_indexing_detected_before_create(self):
        def embed(texts):
            self.sample["sha256"] = "b" * 64
            return [[1], [2]]
        self.embedding.embed.side_effect = embed
        with self.assertRaisesRegex(ValueError, "changed"):
            self.prepare()
        self.assertFalse(self.index.exists())

    def test_wrong_model_rejected(self):
        self.embedding.model_id = "other"
        with self.assertRaisesRegex(ValueError, "embedding model"):
            self.prepare()
        self.open.assert_not_called()
