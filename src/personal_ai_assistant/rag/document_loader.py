
import hashlib
from pathlib import Path

from pypdf import PdfReader

from personal_ai_assistant.rag.document import Document


class DocumentLoader:

    SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}

    def __init__(self, *, advanced: bool = False, ocr: bool = True):
        self._advanced = advanced
        self._ocr = ocr
        self._parser = None
        if advanced:
            self.SUPPORTED_EXTENSIONS = self.SUPPORTED_EXTENSIONS | {".docx", ".html", ".htm"}

    def load(self, path: Path) -> list[Document]:
        path = path.resolve()

        if not path.is_file():
            raise FileNotFoundError(path)

        extension = path.suffix.lower()

        if extension not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type: {extension}"
            )

        document_id = hashlib.sha256(
            str(path).encode("utf-8")
        ).hexdigest()

        if self._advanced and extension in {".pdf", ".docx", ".html", ".htm"}:
            if self._parser is None:
                from personal_ai_assistant.integrations.docling.parser import DoclingParser
                self._parser = DoclingParser(ocr=self._ocr)
            return self._parser.parse(path, document_id)

        if extension == ".pdf":
            return self._load_pdf(path, document_id)

        return self._load_text(path, document_id)

    def load_structured(self, path: Path):
        """Return the native document and the same identity used by load()."""
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        if not self._advanced or path.suffix.lower() not in {".pdf", ".docx", ".html", ".htm"}:
            raise ValueError("Native chunking requires an advanced structured document")
        if self._parser is None:
            from personal_ai_assistant.integrations.docling.parser import DoclingParser
            self._parser = DoclingParser(ocr=self._ocr)
        return self._parser.convert(path), hashlib.sha256(str(path).encode()).hexdigest()

    def _load_text(
        self,
        path: Path,
        document_id: str
    ) -> list[Document]:
        text = path.read_text(
            encoding="utf-8"
        ).strip()

        if not text:
            return []

        return [
            Document(
                document_id=document_id,
                source=str(path),
                text=text
            )
        ]

    def _load_pdf(
        self,
        path: Path,
        document_id: str
    ) -> list[Document]:
        reader = PdfReader(path)

        documents = []

        for page_number, page in enumerate(
            reader.pages, start=1
        ):
            text = (page.extract_text() or "").strip()

            if not text:
                continue

            documents.append(
                Document(
                    document_id=document_id,
                    source=str(path),
                    text=text,
                    page=page_number
                )
            )

        return documents
