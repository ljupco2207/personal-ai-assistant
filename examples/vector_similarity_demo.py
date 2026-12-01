
from personal_ai_assistant.rag.similarity import rank_documents


def main() -> None:
    query = [0.8, 0.6]

    documents = {
        "Document A": [0.9, 0.5],
        "Document B": [-0.6, 0.8],
        "Document C": [-0.8, -0.6],
        "Document D": [1.6, 1.2],
    }

    ranked_documents = rank_documents(query, documents)

    print("Ranked documents:\n")

    for rank, (name, score) in enumerate(
        ranked_documents, start=1
    ):
        print(f"{rank}. {name}: {score:.4f}")


if __name__ == "__main__":
    main()
