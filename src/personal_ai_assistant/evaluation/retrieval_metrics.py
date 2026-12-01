
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class RetrievalMetrics:
    precision: float
    recall: float
    hit: float
    reciprocal_rank: float
    average_precision: float
    ndcg: float


def calculate_metrics(
    retrieved_ids: list[str],
    relevance: dict[str, int],
    k: int = 5
) -> RetrievalMetrics:

    if k <= 0:
        raise ValueError("k must be positive")

    relevant_ids = {
        document_id
        for document_id, grade in relevance.items()
        if grade > 0
    }

    if not relevant_ids:
        raise ValueError(
            "Ranking metrics require an answerable query"
        )

    ranked_ids = retrieved_ids[:k]

    seen: set[str] = set()
    hits = 0
    reciprocal_rank = 0.0
    precision_sum = 0.0
    dcg = 0.0

    for rank, document_id in enumerate(
        ranked_ids, start=1
    ):
        if document_id in seen:
            continue

        seen.add(document_id)

        grade = relevance.get(document_id, 0)

        if grade > 0:
            hits += 1

            if reciprocal_rank == 0:
                reciprocal_rank = 1.0 / rank

            precision_sum += hits / rank

        dcg += (
            (2 ** grade - 1)
            / math.log2(rank + 1)
        )

    ideal_grades = sorted(
        relevance.values(),
        reverse=True
    )[:k]

    idcg = sum(
        (2 ** grade - 1) / math.log2(rank + 1)
        for rank, grade in enumerate(
            ideal_grades, start=1
        )
    )

    return RetrievalMetrics(
        precision=hits / k,
        recall=hits / len(relevant_ids),
        hit=1.0 if hits > 0 else 0.0,
        reciprocal_rank=reciprocal_rank,
        average_precision=(
            precision_sum / len(relevant_ids)
        ),
        ndcg=dcg / idcg if idcg > 0 else 0.0
    )
