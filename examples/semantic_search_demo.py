
from personal_ai_assistant.rag.local_embedding_provider import (
    LocalEmbeddingProvider,
)
from personal_ai_assistant.rag.vector_search import VectorSearch


def main() -> None:
    provider = LocalEmbeddingProvider()

    documents = [
        "To reset your password, visit account settings.",
        "Contact support if you cannot access your account.",
        "Python is a popular language for AI development.",
        "Your order will arrive within three business days.",
        "Two-factor authentication improves account security.",
        "SwiftUI is a framework for building Apple applications.",
    ]

    embeddings = provider.embed(documents)

    engine = VectorSearch(
        dict(zip(documents, embeddings))
    )

    query = "I forgot my login credentials"

    query_embedding = provider.embed([query])[0]

    results = engine.search(
        query_embedding,
        k=3
    )

    print(f"Model: {provider.model_id}")
    print(f"Dimensions: {provider.dimensions}")
    print(f"\nQuery: {query}")
    print("\nSearch results:")

    for rank, (document, score) in enumerate(
        results, start=1
    ):
        print(f"{rank}. [{score:.4f}] {document}")


if __name__ == "__main__":
    main()
