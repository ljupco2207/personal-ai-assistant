
from dataclasses import dataclass
from pathlib import Path

from personal_ai_assistant.rag.vector_store import (
    SearchResult,
)


@dataclass(frozen=True)
class SourceReference:
    source_id: int
    chunk_id: str
    document_id: str
    source: str
    page: int | None
    score: float


@dataclass(frozen=True)
class RAGContext:
    text: str
    sources: tuple[SourceReference, ...]


class ContextBuilder:

    def __init__(
        self,
        max_characters: int = 12000
    ) -> None:
        if max_characters <= 0:
            raise ValueError(
                "Context limit must be positive"
            )

        self._max_characters = max_characters

    def build(
        self,
        results: list[SearchResult]
    ) -> RAGContext:
        sections: list[str] = []
        sources: list[SourceReference] = []

        used_characters = 0
        seen_ids: set[str] = set()

        for result in results:
            chunk = result.chunk

            if chunk.chunk_id in seen_ids:
                continue

            if not chunk.text.strip():
                continue

            source_id = len(sources) + 1

            source_name = Path(chunk.source).name

            header = (
                f"[Source {source_id}]\n"
                f"Document: {source_name}\n"
            )

            if chunk.page is not None:
                header += f"Page: {chunk.page}\n"

            section = f"{header}\n{chunk.text}"

            separator_length = 2 if sections else 0

            required_characters = (
                len(section) + separator_length
            )

            if (
                used_characters + required_characters
                > self._max_characters
            ):
                continue

            sections.append(section)

            sources.append(
                SourceReference(
                    source_id=source_id,
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    source=chunk.source,
                    page=chunk.page,
                    score=result.score
                )
            )

            seen_ids.add(chunk.chunk_id)
            used_characters += required_characters

        return RAGContext(
            text="\n\n".join(sections),
            sources=tuple(sources)
        )
