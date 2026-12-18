
import math
import json
from dataclasses import asdict
from pathlib import Path

import chromadb

from personal_ai_assistant.rag.document import DocumentChunk, DocumentProvenance
from personal_ai_assistant.rag.vector_store import SearchResult


class ChromaVectorStore:

    def __init__(
        self,
        path: Path,
        model_id: str,
        dimensions: int,
        collection_name: str = "assistant_knowledge"
    ) -> None:
        if dimensions <= 0:
            raise ValueError("Dimensions must be positive")

        self._dimensions = dimensions

        self._client = chromadb.PersistentClient(
            path=str(path)
        )

        self._collection = (
            self._client.get_or_create_collection(
                name=collection_name,
                embedding_function=None,
                configuration={
                    "hnsw": {
                        "space": "cosine"
                    }
                },
                metadata={
                    "embedding_model": model_id,
                    "dimensions": dimensions,
                }
            )
        )

        metadata = self._collection.metadata or {}

        if (
            metadata.get("embedding_model") != model_id
            or metadata.get("dimensions") != dimensions
        ):
            raise ValueError(
                "Incompatible embedding configuration"
            )

    def _validate_embedding(
        self,
        embedding: list[float]
    ) -> None:
        if len(embedding) != self._dimensions:
            raise ValueError("Invalid embedding dimensions")

        if not all(math.isfinite(x) for x in embedding):
            raise ValueError("Embedding must be finite")

        if not any(x != 0 for x in embedding):
            raise ValueError("Zero embedding is not allowed")

    def upsert(
        self,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]]
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("Chunk and embedding count mismatch")

        if not chunks:
            return

        for embedding in embeddings:
            self._validate_embedding(embedding)

        self._collection.upsert(
            ids=[chunk.chunk_id for chunk in chunks],
            documents=[chunk.text for chunk in chunks],
            embeddings=embeddings,
            metadatas=[
                {
                    **({"element_id": chunk.element_id} if chunk.element_id is not None else {}),
                    **({"element_type": chunk.element_type} if chunk.element_type is not None else {}),
                    **({"section": chunk.section} if chunk.section is not None else {}),
                    **({"provenance": json.dumps([asdict(p) for p in chunk.provenance])} if chunk.provenance else {}),
                    **({"embedding_text": chunk.embedding_text} if chunk.embedding_text is not None else {}),
                    "document_id": chunk.document_id,
                    "source": chunk.source,
                    "chunk_index": chunk.chunk_index,
                    "token_count": chunk.token_count,
                    "page": (
                        chunk.page
                        if chunk.page is not None
                        else -1
                    ),
                }
                for chunk in chunks
            ]
        )

    def search(
        self,
        query_embedding: list[float],
        k: int = 5,
        document_id: str | None = None
    ) -> list[SearchResult]:
        if k <= 0:
            raise ValueError("k must be positive")

        self._validate_embedding(query_embedding)

        count = self.count()

        if count == 0:
            return []

        where = (
            {"document_id": document_id}
            if document_id is not None
            else None
        )

        response = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(k, count),
            where=where,
            include=[
                "documents",
                "metadatas",
                "distances"
            ]
        )

        results = []

        for chunk_id, text, metadata, distance in zip(
            response["ids"][0],
            response["documents"][0],
            response["metadatas"][0],
            response["distances"][0],
            strict=True
        ):
            chunk = DocumentChunk(
                chunk_id=chunk_id,
                document_id=metadata["document_id"],
                source=metadata["source"],
                text=text,
                chunk_index=metadata["chunk_index"],
                token_count=metadata["token_count"],
                embedding_text=metadata.get("embedding_text"),
                element_id=metadata.get("element_id"),
                element_type=metadata.get("element_type"),
                section=metadata.get("section"),
                provenance=tuple(DocumentProvenance(**p) for p in json.loads(metadata.get("provenance", "[]"))),
                page=(
                    None
                    if metadata["page"] == -1
                    else metadata["page"]
                )
            )

            results.append(
                SearchResult(
                    chunk=chunk,
                    score=1.0 - distance
                )
            )

        return results

    def delete_document(
        self,
        document_id: str
    ) -> None:
        self._collection.delete(
            where={"document_id": document_id}
        )

    def count(self) -> int:
        return self._collection.count()


    def get_chunk_ids(self) -> set[str]:
        response = self._collection.get(
            include=[]
        )

        return set(response["ids"])


    def delete_chunks(
        self,
        chunk_ids: list[str]
    ) -> None:
        if not chunk_ids:
            return

        self._collection.delete(
            ids=chunk_ids
        )
