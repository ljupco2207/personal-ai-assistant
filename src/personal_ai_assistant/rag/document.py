
from dataclasses import dataclass


@dataclass(frozen=True)
class DocumentProvenance:
    page: int
    left: float
    top: float
    right: float
    bottom: float
    coordinate_origin: str


@dataclass(frozen=True)
class Document:
    document_id: str
    source: str
    text: str
    page: int | None = None
    element_id: str | None = None
    element_type: str | None = None
    section: str | None = None
    provenance: tuple[DocumentProvenance, ...] = ()


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    document_id: str
    source: str
    text: str
    chunk_index: int
    token_count: int
    page: int | None = None
    element_id: str | None = None
    element_type: str | None = None
    section: str | None = None
    provenance: tuple[DocumentProvenance, ...] = ()
    embedding_text: str | None = None
