
import math

from sentence_transformers import CrossEncoder
from torch import nn

from personal_ai_assistant.rag.vector_store import (
    SearchResult,
)


class CrossEncoderReranker:

    def __init__(
        self,
        model_name: str = (
            "cross-encoder/ms-marco-MiniLM-L6-v2"
        ),
        batch_size: int = 16,
        device: str | None = None
    ) -> None:
        if batch_size <= 0:
            raise ValueError(
                "Batch size must be positive"
            )

        self._model_name = model_name
        self._batch_size = batch_size

        self._model = CrossEncoder(
            model_name,
            device=device,
            max_length=512
        )

    @property
    def model_id(self) -> str:
        return self._model_name

    def rerank(
        self,
        query: str,
        results: list[SearchResult],
        k: int = 5
    ) -> list[SearchResult]:
        query = query.strip()

        if not query:
            raise ValueError("Query must not be empty")

        if k <= 0:
            raise ValueError("k must be positive")

        if not results:
            return []

        pairs = [
            (query, result.chunk.text)
            for result in results
        ]

        scores = self._model.predict(
            pairs,
            batch_size=self._batch_size,
            show_progress_bar=False,
            activation_fn=nn.Identity(),
            convert_to_numpy=True
        )

        reranked: list[SearchResult] = []

        for result, score in zip(
            results,
            scores,
            strict=True
        ):
            relevance = float(score)

            if not math.isfinite(relevance):
                raise ValueError(
                    "Reranking score must be finite"
                )

            reranked.append(
                SearchResult(
                    chunk=result.chunk,
                    score=relevance
                )
            )

        reranked.sort(
            key=lambda result: (
                -result.score,
                result.chunk.chunk_id
            )
        )

        return reranked[:k]
