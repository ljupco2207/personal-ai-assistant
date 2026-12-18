"""Validate and fingerprint the committed corpus using local PDF fixtures."""
import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from pypdf import PdfWriter

from personal_ai_assistant.evaluation import sample_documents as samples


def pdf_bytes(pages=9):
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=100, height=100)
    stream = io.BytesIO()
    writer.write(stream)
    return stream.getvalue()


class SampleDocumentTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "docling-report.pdf"
        self.data = pdf_bytes()

    def test_valid_pdf_needs_no_download_manifest(self):
        self.path.write_bytes(self.data)
        result = samples.verify_sample_document(self.path)
        self.assertEqual(result["sha256"], hashlib.sha256(self.data).hexdigest())
        self.assertEqual(result["size_bytes"], len(self.data))
        self.assertEqual(result["source_url"], samples.DOCLING_REPORT_URL)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_missing_pdf_explains_repository_restore(self):
        with self.assertRaisesRegex(ValueError, "Restore it from the repository"):
            samples.verify_sample_document(self.path)

    def test_changed_pdf_changes_fingerprint(self):
        self.path.write_bytes(self.data)
        first = samples.verify_sample_document(self.path)
        self.path.write_bytes(self.data + b"\n")
        second = samples.verify_sample_document(self.path)
        self.assertNotEqual(first["sha256"], second["sha256"])

    def test_wrong_pdf_structure_and_html_rejected(self):
        for data in (b"<html>error</html>", pdf_bytes(1), b"%PDF-1.4\ntruncated"):
            with self.subTest(data=data[:20]):
                self.path.write_bytes(data)
                with self.assertRaises(ValueError):
                    samples.verify_sample_document(self.path)

    def test_empty_or_oversized_pdf_rejected(self):
        self.path.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "size limit"):
            samples.verify_sample_document(self.path)
        self.path.write_bytes(self.data)
        with patch.object(samples, "MAX_SIZE", len(self.data) - 1):
            with self.assertRaisesRegex(ValueError, "size limit"):
                samples.verify_sample_document(self.path)
