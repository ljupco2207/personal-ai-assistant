from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from personal_ai_assistant.integrations.docling.parser import DoclingParser
from personal_ai_assistant.rag.document_loader import DocumentLoader


def test_structured_elements(tmp_path):
    bbox = NS(l=1, t=4, r=3, b=2, coord_origin=NS(value="BOTTOMLEFT"))
    heading = NS(label="section_header", text="Revenue", prov=[])
    table = Mock(label="table", prov=[NS(page_no=2, bbox=bbox)])
    table.export_to_markdown.return_value = "| Year | Revenue |"
    doc = Mock()
    doc.iterate_items.return_value = [(heading, 1), (table, 1), (NS(label="picture"), 1)]
    converter = Mock()
    converter.convert.return_value = NS(status="success", document=doc)
    elements = DoclingParser(converter=converter).parse(tmp_path / "report.pdf", "id")
    assert len(elements) == 2
    assert elements[1].section == "Revenue"
    assert elements[1].page == 2
    assert elements[1].provenance[0].coordinate_origin == "BOTTOMLEFT"
    assert elements[1].text == "| Year | Revenue |"
    assert elements[0].element_id != elements[1].element_id


@pytest.mark.parametrize("status", ["failure", "partial_success"])
def test_reject_incomplete_conversion(tmp_path, status):
    converter = Mock()
    converter.convert.return_value = NS(status=status)
    with pytest.raises(ValueError):
        DoclingParser(converter=converter).parse(tmp_path / "report.pdf", "id")


def test_basic_default(tmp_path):
    path = tmp_path / "test.txt"
    path.write_text("hello")
    assert DocumentLoader().load(path)[0].element_id is None
    assert ".docx" not in DocumentLoader().SUPPORTED_EXTENSIONS
    assert ".docx" in DocumentLoader(advanced=True).SUPPORTED_EXTENSIONS


def test_advanced_loader_reuses_parser(tmp_path):
    path = tmp_path / "test.pdf"
    path.touch()
    loader = DocumentLoader(advanced=True)
    loader._parser = Mock()
    loader._parser.parse.return_value = []
    loader.load(path)
    loader.load(path)
    assert loader._parser.parse.call_count == 2
