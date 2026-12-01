
from pathlib import Path

from personal_ai_assistant.rag.document_loader import (
    DocumentLoader,
)
from personal_ai_assistant.rag.text_chunker import TextChunker
from personal_ai_assistant.rag.document_ingestion import (
    DocumentIngestionService,
)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]

    workspace = project_root / "assistant_workspace"

    service = DocumentIngestionService(
        loader=DocumentLoader(),
        chunker=TextChunker(
            chunk_size=200,
            overlap=40
        )
    )

    chunks = service.ingest_directory(workspace)

    print(f"Total chunks: {len(chunks)}")

    for chunk in chunks:
        print("\n" + "-" * 50)
        print(f"Source: {chunk.source}")
        print(f"Page: {chunk.page}")
        print(f"Chunk index: {chunk.chunk_index}")
        print(f"Tokens: {chunk.token_count}")
        print(f"Chunk ID: {chunk.chunk_id[:12]}")
        print(f"Text: {chunk.text[:150]}...")


if __name__ == "__main__":
    main()
