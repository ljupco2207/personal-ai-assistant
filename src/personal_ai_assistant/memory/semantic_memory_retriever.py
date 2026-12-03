
from math import isfinite, sqrt

from personal_ai_assistant.memory.memory_ranker import (
    MemoryRanker,
)
from personal_ai_assistant.memory.memory_search_result import (
    MemorySearchResult,
)
from personal_ai_assistant.memory.memory_store import (
    MemoryStore,
)
from personal_ai_assistant.memory.memory_type import (
    MemoryType,
)
from personal_ai_assistant.rag.embedding_provider import (
    EmbeddingProvider,
)


class SemanticMemoryRetriever:

    def __init__(
        self,
        store: MemoryStore,
        embedding_provider: EmbeddingProvider,
        ranker: MemoryRanker | None = None,
    ) -> None:

        self.store = store
        self.embedding_provider = embedding_provider

        self.ranker = (
            ranker
            if ranker is not None
            else MemoryRanker()
        )

    def retrieve(
        self,
        user_id: str,
        query: str,
        k: int = 5,
        memory_type: MemoryType | None = None,
    ) -> list[MemorySearchResult]:

        if not user_id.strip():
            raise ValueError(
                "user_id must not be empty"
            )

        if not query.strip():
            raise ValueError(
                "query must not be empty"
            )

        if (
            isinstance(k, bool)
            or not isinstance(k, int)
            or k <= 0
        ):
            raise ValueError(
                "k must be a positive integer"
            )

        memories = self.store.list_memories(
            user_id=user_id,
            memory_type=memory_type,
            active_only=True,
        )

        # Defense-in-depth user isolation.
        memories = [
            memory
            for memory in memories
            if memory.user_id == user_id
            and memory.is_available()
            and (
                memory_type is None
                or memory.memory_type == memory_type
            )
        ]

        if not memories:
            return []

        texts = [query.strip()]

        texts.extend(
            f"{memory.key.replace('_', ' ')}: "
            f"{memory.content}"
            for memory in memories
        )

        embeddings = self.embedding_provider.embed(
            texts
        )

        if len(embeddings) != len(texts):
            raise ValueError(
                "Unexpected number of embeddings"
            )

        query_embedding = embeddings[0]
        memory_embeddings = embeddings[1:]

        candidates = []

        for memory, embedding in zip(
            memories,
            memory_embeddings,
            strict=True,
        ):

            similarity = self.cosine_similarity(
                query_embedding,
                embedding,
            )

            candidates.append(
                (memory, similarity)
            )

        return self.ranker.rank(
            candidates=candidates,
            k=k,
        )

    @staticmethod
    def cosine_similarity(
        first: list[float],
        second: list[float],
    ) -> float:

        if not first or not second:
            raise ValueError(
                "Embeddings must not be empty"
            )

        if len(first) != len(second):
            raise ValueError(
                "Embedding dimensions do not match"
            )

        if not all(
            isfinite(value)
            for vector in (first, second)
            for value in vector
        ):
            raise ValueError(
                "Embeddings must contain finite values"
            )

        dot_product = sum(
            a * b
            for a, b in zip(
                first,
                second,
                strict=True,
            )
        )

        first_norm = sqrt(
            sum(value ** 2 for value in first)
        )

        second_norm = sqrt(
            sum(value ** 2 for value in second)
        )

        if first_norm == 0 or second_norm == 0:
            raise ValueError(
                "Embedding norm must not be zero"
            )

        similarity = (
            dot_product
            / (first_norm * second_norm)
        )

        return max(
            -1.0,
            min(1.0, similarity),
        )
