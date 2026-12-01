
from dataclasses import dataclass


@dataclass(frozen=True)
class Document:
    document_id: str
    source: str
    text: str
    page: int | None = None


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    document_id: str
    source: str
    text: str
    chunk_index: int
    token_count: int
    page: int | None = None
