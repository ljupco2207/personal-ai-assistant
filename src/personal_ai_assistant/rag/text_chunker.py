
import hashlib

from transformers import AutoTokenizer

from personal_ai_assistant.rag.document import (
    Document,
    DocumentChunk,
)


class TextChunker:

    def __init__(
        self,
        model_name: str = (
            "sentence-transformers/all-MiniLM-L6-v2"
        ),
        chunk_size: int = 200,
        overlap: int = 40
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("Chunk size must be positive")

        if overlap < 0 or overlap >= chunk_size:
            raise ValueError("Invalid chunk overlap")

        self._tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            use_fast=True
        )

        if not self._tokenizer.is_fast:
            raise ValueError("Fast tokenizer required")

        self._chunk_size = chunk_size
        self._overlap = overlap

    def chunk(
        self,
        document: Document
    ) -> list[DocumentChunk]:
        encoded = self._tokenizer(
            document.text,
            add_special_tokens=False,
            truncation=False,
            return_offsets_mapping=True,
            verbose=False
        )

        offsets = encoded["offset_mapping"]

        if not offsets:
            return []

        chunks = []
        start = 0
        chunk_index = 0

        while start < len(offsets):
            end = min(
                start + self._chunk_size,
                len(offsets)
            )

            char_start = offsets[start][0]
            char_end = offsets[end - 1][1]

            text = document.text[
                char_start:char_end
            ].strip()

            identity = (
                f"{document.document_id}:"
                f"{document.page}:"
                f"{chunk_index}:"
                f"{text}"
            )

            if document.element_id is not None:
                identity = f"element:{document.element_id}:{identity}"

            chunk_id = hashlib.sha256(
                identity.encode("utf-8")
            ).hexdigest()

            if text:
                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        document_id=document.document_id,
                        source=document.source,
                        text=text,
                        chunk_index=chunk_index,
                        token_count=end - start,
                        page=document.page,
                        element_id=document.element_id,
                        element_type=document.element_type,
                        section=document.section,
                        provenance=document.provenance
                    )
                )

            if end == len(offsets):
                break

            start = end - self._overlap
            chunk_index += 1

        return chunks
