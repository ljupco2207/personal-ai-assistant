import argparse
from pathlib import Path

from personal_ai_assistant.integrations.docling.chunking import DoclingChunker
from personal_ai_assistant.rag.document_loader import DocumentLoader


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('path', type=Path)
    parser.add_argument('--strategy', choices=['hybrid', 'hierarchical'], default='hybrid')
    parser.add_argument('--max-tokens', type=int, default=200)
    args = parser.parse_args()
    loader = DocumentLoader(advanced=True)
    document, document_id = loader.load_structured(args.path)
    chunks = DoclingChunker(args.strategy, max_tokens=args.max_tokens).chunk(
        document, document_id, str(args.path.resolve()))
    print('Chunks:', len(chunks))
    print('Unique IDs:', len({c.chunk_id for c in chunks}))
    print('Maximum contextualized tokens:', max((c.token_count for c in chunks), default=0))
    for chunk in chunks[:3]:
        print(chunk.section, chunk.page, chunk.element_type)
        print(chunk.embedding_text)


if __name__ == '__main__':
    main()
