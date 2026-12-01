
from unittest.mock import patch

import pytest

from personal_ai_assistant.rag.document_loader import (
    DocumentLoader,
)


@pytest.mark.parametrize("extension", [".txt", ".md"])
def test_load_text_document(tmp_path, extension):
    path = tmp_path / f"document{extension}"
    path.write_text("Hello AI", encoding="utf-8")

    documents = DocumentLoader().load(path)

    assert len(documents) == 1
    assert documents[0].text == "Hello AI"
    assert documents[0].source == str(path.resolve())
    assert documents[0].page is None


def test_empty_document(tmp_path):
    path = tmp_path / "empty.txt"
    path.write_text("   \n", encoding="utf-8")

    assert DocumentLoader().load(path) == []


def test_missing_document(tmp_path):
    with pytest.raises(FileNotFoundError):
        DocumentLoader().load(
            tmp_path / "missing.txt"
        )


def test_unsupported_extension(tmp_path):
    path = tmp_path / "document.csv"
    path.write_text("a,b,c", encoding="utf-8")

    with pytest.raises(ValueError):
        DocumentLoader().load(path)


def test_document_id_is_stable(tmp_path):
    path = tmp_path / "document.txt"
    path.write_text("Original text", encoding="utf-8")

    loader = DocumentLoader()

    first = loader.load(path)[0]

    path.write_text("Updated text", encoding="utf-8")

    second = loader.load(path)[0]

    assert first.document_id == second.document_id
    assert first.text != second.text


def test_different_documents_have_different_ids(tmp_path):
    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"

    first.write_text("Same text", encoding="utf-8")
    second.write_text("Same text", encoding="utf-8")

    loader = DocumentLoader()

    assert (
        loader.load(first)[0].document_id
        != loader.load(second)[0].document_id
    )


def test_load_pdf(tmp_path):
    path = tmp_path / "document.pdf"
    path.touch()

    with patch(
        "personal_ai_assistant.rag."
        "document_loader.PdfReader"
    ) as reader:
        from unittest.mock import MagicMock

        first_page = MagicMock()
        first_page.extract_text.return_value = "Page one"

        second_page = MagicMock()
        second_page.extract_text.return_value = ""

        third_page = MagicMock()
        third_page.extract_text.return_value = "Page three"

        reader.return_value.pages = [
            first_page,
            second_page,
            third_page,
        ]

        documents = DocumentLoader().load(path)

    assert len(documents) == 2
    assert documents[0].page == 1
    assert documents[1].page == 3
    assert documents[0].text == "Page one"
    assert documents[1].text == "Page three"

    assert (
        documents[0].document_id
        == documents[1].document_id
    )
