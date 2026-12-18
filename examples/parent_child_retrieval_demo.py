"""Compare child and parent retrieval in an isolated temporary corpus."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from personal_ai_assistant.integrations.docling.chunking import DoclingChunker
from personal_ai_assistant.rag.document_loader import DocumentLoader
from personal_ai_assistant.rag.local_embedding_provider import LocalEmbeddingProvider
from personal_ai_assistant.rag.chroma_vector_store import ChromaVectorStore
from personal_ai_assistant.rag.retriever import SemanticRetriever
from personal_ai_assistant.rag.parent_child_chunker import build_parent_groups
from personal_ai_assistant.rag.parent_document_store import SQLiteParentDocumentStore
from personal_ai_assistant.rag.parent_child_retriever import ParentChildRetriever

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('document', type=Path)
    parser.add_argument('query')
    args = parser.parse_args()
    doc, doc_id = DocumentLoader(advanced=True).load_structured(args.document)
    children = DoclingChunker('hybrid', max_tokens=200).chunk(doc, doc_id, str(args.document.resolve()))
    groups = build_parent_groups(children)
    print('Children:', len(children), 'Parents:', len(groups))
    embedding = LocalEmbeddingProvider()
    with TemporaryDirectory() as directory:
        path = Path(directory)
        store = ChromaVectorStore(path=path/'chroma', model_id=embedding.model_id, dimensions=embedding.dimensions)
        store.upsert(children, embedding.embed([c.embedding_text or c.text for c in children]))
        parents = SQLiteParentDocumentStore(path/'parents.db')
        parents.replace_all(groups)
        dense = SemanticRetriever(embedding, store)
        for name, retriever in [('Direct', dense), ('Parent-child', ParentChildRetriever(dense, parents))]:
            results = retriever.retrieve(args.query, k=3)
            print(f'\n{name}: {len(results)} results; {sum(r.chunk.token_count for r in results)} source tokens')
            for r in results:
                print(r.chunk.page, r.chunk.section, r.score, r.chunk.token_count, r.chunk.text[:400])

if __name__ == '__main__':
    main()
