
from personal_ai_assistant.evaluation.retrieval_metrics import (
    calculate_metrics,
)


def main() -> None:
    relevance = {
        "doc_a": 3,
        "doc_b": 2,
        "doc_c": 1
    }

    retrieved_ids = [
        "doc_x",
        "doc_y",
        "doc_c",
        "doc_b",
        "doc_a"
    ]

    metrics = calculate_metrics(
        retrieved_ids=retrieved_ids,
        relevance=relevance,
        k=5
    )

    print("Retrieval Evaluation")
    print("-" * 40)

    print(f"Precision@5: {metrics.precision:.4f}")
    print(f"Recall@5:    {metrics.recall:.4f}")
    print(f"Hit@5:       {metrics.hit:.4f}")
    print(f"RR@5:        {metrics.reciprocal_rank:.4f}")
    print(f"AP@5:        {metrics.average_precision:.4f}")
    print(f"nDCG@5:      {metrics.ndcg:.4f}")


if __name__ == "__main__":
    main()
