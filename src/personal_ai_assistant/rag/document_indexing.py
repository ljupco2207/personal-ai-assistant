
from dataclasses import dataclass
from pathlib import Path

from personal_ai_assistant.rag.document_ingestion import (
    DocumentIngestionService,
)
from personal_ai_assistant.rag.embedding_provider import (
    EmbeddingProvider,
)
from personal_ai_assistant.rag.vector_store import VectorStore


@dataclass(frozen=True)
class IndexingResult:
    added: int
    removed: int
    unchanged: int
    total: int


class DocumentIndexingService:

    def __init__(
        self,
        ingestion: DocumentIngestionService,
        embedding_provider: EmbeddingProvider,
        vector_store: VectorStore
    ) -> None:
        self._ingestion = ingestion
        self._embedding_provider = embedding_provider
        self._vector_store = vector_store

    def synchronize(
        self,
        directory: Path
    ) -> IndexingResult:
        chunks = self._ingestion.ingest_directory(
            directory
        )

        chunk_lookup = {
            chunk.chunk_id: chunk
            for chunk in chunks
        }

        current_ids = set(chunk_lookup)
        stored_ids = self._vector_store.get_chunk_ids()

        new_ids = current_ids - stored_ids
        obsolete_ids = stored_ids - current_ids
        unchanged_ids = current_ids & stored_ids

        if new_ids:
            new_chunks = [
                chunk_lookup[chunk_id]
                for chunk_id in sorted(new_ids)
            ]

            embeddings = self._embedding_provider.embed(
                [chunk.embedding_text if chunk.embedding_text is not None else chunk.text
                 for chunk in new_chunks]
            )

            self._vector_store.upsert(
                new_chunks,
                embeddings
            )

        if obsolete_ids:
            self._vector_store.delete_chunks(
                sorted(obsolete_ids)
            )

        return IndexingResult(
            added=len(new_ids),
            removed=len(obsolete_ids),
            unchanged=len(unchanged_ids),
            total=self._vector_store.count()
        )
