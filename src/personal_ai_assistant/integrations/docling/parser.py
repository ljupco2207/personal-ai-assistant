from pathlib import Path

from personal_ai_assistant.rag.document import Document, DocumentProvenance


class DoclingParser:
    def __init__(self, *, ocr: bool = True, converter=None):
        if converter is None:
            try:
                from docling.datamodel.base_models import InputFormat
                from docling.datamodel.pipeline_options import PdfPipelineOptions
                from docling.document_converter import DocumentConverter, PdfFormatOption
            except ImportError as exc:
                raise RuntimeError("Docling requires uv sync --extra document-intelligence") from exc
            options = PdfPipelineOptions(do_ocr=ocr)
            converter = DocumentConverter(format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=options)
            })
        self._converter = converter

    def convert(self, path: Path):
        result = self._converter.convert(path)
        if getattr(result.status, "value", result.status) != "success":
            raise ValueError(f"Document conversion did not succeed: {result.status}")
        return result.document

    def parse(self, path: Path, document_id: str) -> list[Document]:
        document = self.convert(path)
        elements = []
        section = None
        for index, (item, _) in enumerate(document.iterate_items()):
            label = str(getattr(item.label, "value", item.label))
            if label in {"picture", "page_header", "page_footer"}:
                continue
            text = (item.export_to_markdown(doc=document) if label == "table"
                    else getattr(item, "text", ""))
            text = (text or "").strip()
            if not text:
                continue
            if label in {"title", "section_header"}:
                section = text
            provenance = tuple(
                DocumentProvenance(p.page_no, p.bbox.l, p.bbox.t, p.bbox.r,
                                   p.bbox.b, str(p.bbox.coord_origin.value))
                for p in getattr(item, "prov", ())
            )
            elements.append(Document(
                document_id=document_id, source=str(path), text=text,
                page=provenance[0].page if provenance else None,
                element_id=str(index), element_type=label, section=section,
                provenance=provenance,
            ))
        return elements
