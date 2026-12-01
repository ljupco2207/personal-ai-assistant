
from sentence_transformers import SentenceTransformer


class LocalEmbeddingProvider:

    def __init__(
        self,
        model_name: str = (
            "sentence-transformers/all-MiniLM-L6-v2"
        ),
        batch_size: int = 32,
        device: str | None = None
    ) -> None:
        if batch_size <= 0:
            raise ValueError("Batch size must be positive")

        self._model_id = model_name
        self._batch_size = batch_size

        self._model = SentenceTransformer(
            model_name,
            device=device
        )

        dimensions = (
            self._model.get_embedding_dimension()
        )

        if dimensions is None:
            raise ValueError(
                "Unable to determine embedding dimensions"
            )

        self._dimensions = dimensions

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed(
        self,
        texts: list[str]
    ) -> list[list[float]]:
        if not texts:
            return []

        if any(not text.strip() for text in texts):
            raise ValueError("Texts must not be empty")

        embeddings = self._model.encode(
            texts,
            batch_size=self._batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False
        )

        return embeddings.tolist()
