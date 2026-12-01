
from personal_ai_assistant.rag.vector_search import VectorSearch


def main() -> None:
    documents = {
        "Document A": [0.9, 0.5],
        "Document B": [-0.6, 0.8],
        "Document C": [-0.8, -0.6],
        "Document D": [1.6, 1.2],
    }

    engine = VectorSearch(documents)

    results = engine.search(
        query=[0.8, 0.6],
        k=2
    )

    print("Top 2 results:\n")

    for rank, (name, score) in enumerate(
        results, start=1
    ):
        print(f"{rank}. {name}: {score:.4f}")


if __name__ == "__main__":
    main()
