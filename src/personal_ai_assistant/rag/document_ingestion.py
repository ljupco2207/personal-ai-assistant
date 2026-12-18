
from pathlib import Path

from personal_ai_assistant.rag.document import DocumentChunk
from personal_ai_assistant.rag.document_loader import (
    DocumentLoader,
)
from personal_ai_assistant.rag.text_chunker import TextChunker


class DocumentIngestionService:

    def __init__(
        self,
        loader: DocumentLoader,
        chunker: TextChunker,
        *,
        native_chunker=None
    ) -> None:
        self._loader = loader
        self._chunker = chunker
        self._native_chunker = native_chunker

    def ingest(
        self,
        path: Path
    ) -> list[DocumentChunk]:
        if self._native_chunker is not None and path.suffix.lower() in {".pdf", ".docx", ".html", ".htm"}:
            document, document_id = self._loader.load_structured(path)
            return self._native_chunker.chunk(document, document_id, str(path.resolve()))
        documents = self._loader.load(path)

        chunks = []

        for document in documents:
            chunks.extend(
                self._chunker.chunk(document)
            )

        return chunks

    def ingest_directory(
        self,
        directory: Path
    ) -> list[DocumentChunk]:
        if not directory.is_dir():
            raise NotADirectoryError(directory)

        chunks = []

        for path in sorted(directory.rglob("*")):
            if (
                path.is_file()
                and not path.is_symlink()
                and path.suffix.lower()
                in self._loader.SUPPORTED_EXTENSIONS
            ):
                chunks.extend(self.ingest(path))

        return chunks
