
from pathlib import Path

from personal_ai_assistant.rag.document_loader import (
    DocumentLoader,
)
from personal_ai_assistant.rag.text_chunker import (
    TextChunker,
)
from personal_ai_assistant.rag.document_ingestion import (
    DocumentIngestionService,
)
from personal_ai_assistant.rag.local_embedding_provider import (
    LocalEmbeddingProvider,
)
from personal_ai_assistant.rag.vector_search import (
    VectorSearch,
)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    workspace = project_root / "assistant_workspace"

    provider = LocalEmbeddingProvider()

    ingestion = DocumentIngestionService(
        loader=DocumentLoader(),
        chunker=TextChunker(
            model_name=provider.model_id,
            chunk_size=200,
            overlap=40
        )
    )

    chunks = ingestion.ingest_directory(workspace)

    if not chunks:
        print("No documents found.")
        return

    print(f"Loaded chunks: {len(chunks)}")

    embeddings = provider.embed(
        [chunk.text for chunk in chunks]
    )

    chunk_lookup = {
        chunk.chunk_id: chunk
        for chunk in chunks
    }

    vector_search = VectorSearch(
        {
            chunk.chunk_id: embedding
            for chunk, embedding in zip(
                chunks, embeddings, strict=True
            )
        }
    )

    print("Knowledge base ready.")
    print("Type /exit to quit.")

    while True:
        query = input("\nSearch: ").strip()

        if query.lower() == "/exit":
            break

        if not query:
            continue

        query_embedding = provider.embed([query])[0]

        results = vector_search.search(
            query_embedding,
            k=3
        )

        for rank, (chunk_id, score) in enumerate(
            results, start=1
        ):
            chunk = chunk_lookup[chunk_id]

            print(f"\nRank: {rank}")
            print(f"Score: {score:.4f}")
            print(f"Source: {Path(chunk.source).name}")
            print(f"Page: {chunk.page}")
            print(f"Text: {chunk.text}")


if __name__ == "__main__":
    main()
