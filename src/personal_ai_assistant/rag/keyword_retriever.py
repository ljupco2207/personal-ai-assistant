
import re

from rank_bm25 import BM25Okapi

from personal_ai_assistant.rag.document import (
    DocumentChunk,
)
from personal_ai_assistant.rag.vector_store import (
    SearchResult,
)


class KeywordRetriever:

    def __init__(
        self,
        chunks: list[DocumentChunk]
    ) -> None:
        self._chunks: list[DocumentChunk] = []
        self._tokenized_corpus: list[list[str]] = []

        for chunk in chunks:
            tokens = self._tokenize(chunk.text)

            if tokens:
                self._chunks.append(chunk)
                self._tokenized_corpus.append(tokens)

        self._index = (
            BM25Okapi(self._tokenized_corpus)
            if self._tokenized_corpus
            else None
        )

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(
            r"\w+",
            text.casefold()
        )

    def retrieve(
        self,
        query: str,
        k: int = 5
    ) -> list[SearchResult]:
        query = query.strip()

        if not query:
            raise ValueError("Query must not be empty")

        if k <= 0:
            raise ValueError("k must be positive")

        query_tokens = self._tokenize(query)

        if not query_tokens or self._index is None:
            return []

        scores = self._index.get_scores(query_tokens)

        query_terms = set(query_tokens)

        results = [
            SearchResult(
                chunk=chunk,
                score=float(score)
            )
            for chunk, tokens, score in zip(
                self._chunks,
                self._tokenized_corpus,
                scores,
                strict=True
            )
            if query_terms.intersection(tokens)
        ]

        results.sort(
            key=lambda result: result.score,
            reverse=True
        )

        return results[:k]
