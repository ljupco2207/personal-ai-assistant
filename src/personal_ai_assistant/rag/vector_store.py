
from dataclasses import dataclass
from typing import Protocol

from personal_ai_assistant.rag.document import DocumentChunk


@dataclass(frozen=True)
class SearchResult:
    chunk: DocumentChunk
    score: float


class VectorStore(Protocol):

    def upsert(
        self,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]]
    ) -> None:
        ...

    def search(
        self,
        query_embedding: list[float],
        k: int = 5,
        document_id: str | None = None
    ) -> list[SearchResult]:
        ...

    def delete_document(
        self,
        document_id: str
    ) -> None:
        ...

    def count(self) -> int:
        ...

    def get_chunk_ids(self) -> set[str]:
        ...


    def delete_chunks(
        self,
        chunk_ids: list[str]
    ) -> None:
        ...
