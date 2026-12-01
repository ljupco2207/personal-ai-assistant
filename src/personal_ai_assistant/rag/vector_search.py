
import numpy as np


class VectorSearch:
    def __init__(
        self,
        documents: dict[str, list[float]]
    ) -> None:
        if not documents:
            raise ValueError("Documents must not be empty")

        self._names = list(documents.keys())

        matrix = np.array(
            list(documents.values()),
            dtype=np.float32
        )

        if matrix.ndim != 2 or matrix.shape[1] == 0:
            raise ValueError("Invalid document dimensions")

        if not np.isfinite(matrix).all():
            raise ValueError("Vectors must be finite")

        magnitudes = np.linalg.norm(
            matrix,
            axis=1,
            keepdims=True
        )

        if np.any(magnitudes == 0):
            raise ValueError("Zero vectors are not allowed")

        self._matrix = matrix / magnitudes

    def search(
        self,
        query: list[float],
        k: int = 3
    ) -> list[tuple[str, float]]:
        if k <= 0:
            raise ValueError("k must be positive")

        vector = np.array(query, dtype=np.float32)

        if vector.shape != (self._matrix.shape[1],):
            raise ValueError("Invalid query dimensions")

        if not np.isfinite(vector).all():
            raise ValueError("Query must be finite")

        magnitude = np.linalg.norm(vector)

        if magnitude == 0:
            raise ValueError("Query must not be a zero vector")

        normalized_query = vector / magnitude

        scores = self._matrix @ normalized_query

        indices = np.argsort(-scores)[:k]

        return [
            (
                self._names[index],
                float(scores[index])
            )
            for index in indices
        ]
