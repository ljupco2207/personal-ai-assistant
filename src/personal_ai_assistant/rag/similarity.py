
import math
from collections.abc import Sequence


def cosine_similarity(
    a: Sequence[float],
    b: Sequence[float]
) -> float:
    if len(a) != len(b):
        raise ValueError("Vectors must have equal dimensions")

    if not a:
        raise ValueError("Vectors must not be empty")

    dot_product = sum(x * y for x, y in zip(a, b))

    magnitude_a = math.sqrt(sum(x * x for x in a))
    magnitude_b = math.sqrt(sum(y * y for y in b))

    if magnitude_a == 0 or magnitude_b == 0:
        raise ValueError("Vectors must have non-zero magnitude")

    return dot_product / (magnitude_a * magnitude_b)


def rank_documents(
    query: list[float],
    documents: dict[str, list[float]]
) -> list[tuple[str, float]]:
    scores = [
        (name, cosine_similarity(query, embedding))
        for name, embedding in documents.items()
    ]

    return sorted(
        scores,
        key=lambda item: item[1],
        reverse=True
    )

