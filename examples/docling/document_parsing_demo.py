import argparse
from pathlib import Path

from personal_ai_assistant.rag.document_loader import DocumentLoader


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--no-ocr", action="store_true")
    args = parser.parse_args()
    documents = DocumentLoader(advanced=True, ocr=not args.no_ocr).load(args.path)
    print("Elements:", len(documents))
    for document in documents[:10]:
        print(document.element_type, document.page, document.section)
        print(document.text[:200])
    print("Tables:", sum(d.element_type == "table" for d in documents))


if __name__ == "__main__":
    main()
