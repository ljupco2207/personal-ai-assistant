"""Validate the committed, versioned Docling benchmark sample."""
import hashlib
from pathlib import Path

from pypdf import PdfReader

SAMPLE_DIRECTORY = Path("data/samples")
DOCLING_REPORT = SAMPLE_DIRECTORY / "docling-report.pdf"
DOCLING_REPORT_URL = "https://arxiv.org/pdf/2408.09869v5"
DOCLING_REPORT_PAGES = 9
MAX_SIZE = 32 * 1024 * 1024


def verify_sample_document(path: Path = DOCLING_REPORT) -> dict:
    """Check the sample structure and fingerprint the exact local bytes.

    The committed PDF and its source attribution define the corpus; the
    fingerprint detects changes for index invalidation, not authorship.
    No downloads, auxiliary download manifest, or network calls are needed.
    """
    if not path.is_file():
        raise ValueError(f"Missing committed sample PDF: {path}. Restore it from the repository.")
    size = path.stat().st_size
    if not 0 < size <= MAX_SIZE:
        raise ValueError("Sample PDF is empty or exceeds the size limit")
    with path.open("rb") as file:
        if file.read(5) != b"%PDF-":
            raise ValueError("Sample content is not a PDF")
        file.seek(max(0, size - 4096))
        if not file.read().rstrip().endswith(b"%%EOF"):
            raise ValueError("Sample PDF appears incomplete")
        file.seek(0)
        sha256 = hashlib.file_digest(file, "sha256").hexdigest()
    try:
        reader = PdfReader(path)
        if reader.is_encrypted or len(reader.pages) != DOCLING_REPORT_PAGES:
            raise ValueError("Unexpected sample PDF structure")
    except Exception as exc:
        raise ValueError("Expected a readable nine-page sample PDF") from exc
    return {"source_url": DOCLING_REPORT_URL, "sha256": sha256, "size_bytes": size}
