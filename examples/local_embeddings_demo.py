
from sentence_transformers import SentenceTransformer


def main() -> None:
    model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    texts = [
        "How do I reset my password?",
        "I forgot my login credentials.",
        "The weather is sunny today.",
    ]

    embeddings = model.encode(
        texts,
        normalize_embeddings=True
    )

    print(f"Shape: {embeddings.shape}")
    print(f"Dimensions: {embeddings.shape[1]}")
    print(f"Data type: {embeddings.dtype}")

    for text, embedding in zip(texts, embeddings):
        print(f"\nText: {text}")
        print(f"First 5 values: {embedding[:5]}")

    scores = embeddings @ embeddings.T

    print("\nSimilarity matrix:")
    print(scores)


if __name__ == "__main__":
    main()
