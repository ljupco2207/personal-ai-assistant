"""Create or verify the dedicated local Docling query index."""
import argparse

from personal_ai_assistant.evaluation.sample_documents import DOCLING_REPORT, verify_sample_document
from personal_ai_assistant.evaluation.sample_index import (
    DOCLING_INDEX, EMBEDDING_MODEL, CHUNK_TOKENS, prepare_sample_index,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        verify_sample_document()
        from personal_ai_assistant.integrations.docling.chunking import DoclingChunker
        from personal_ai_assistant.rag.chroma_vector_store import ChromaVectorStore
        from personal_ai_assistant.rag.document_loader import DocumentLoader
        from personal_ai_assistant.rag.local_embedding_provider import LocalEmbeddingProvider

        def load_chunks(path):
            document, document_id = DocumentLoader(advanced=True).load_structured(path)
            return DoclingChunker("hybrid", model_name=EMBEDDING_MODEL, max_tokens=CHUNK_TOKENS).chunk(
                document, document_id, str(path.resolve()))

        def open_store(path, embedding):
            return ChromaVectorStore(path=path, model_id=embedding.model_id, dimensions=embedding.dimensions)

        count, created = prepare_sample_index(
            DOCLING_REPORT, DOCLING_INDEX, LocalEmbeddingProvider(model_name=EMBEDDING_MODEL),
            load_chunks, open_store,
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Sample indexing failed: {exc}\n")
    print("Created:" if created else "Verified existing index:", DOCLING_INDEX)
    print("Indexed chunks:", count)


if __name__ == "__main__":
    main()
