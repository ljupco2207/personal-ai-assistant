"""Adapt native Docling chunks to the application retrieval model."""
import hashlib
import json
from dataclasses import asdict

from personal_ai_assistant.rag.document import DocumentChunk, DocumentProvenance


class DoclingChunker:
    def __init__(self, strategy="hybrid", *, model_name="sentence-transformers/all-MiniLM-L6-v2",
                 max_tokens=200, tokenizer=None, chunker=None):
        if strategy not in {"hybrid", "hierarchical"}:
            raise ValueError("Unknown native chunking strategy")
        if max_tokens <= 0:
            raise ValueError("Token budget must be positive")
        if tokenizer is None:
            from transformers import AutoTokenizer
            from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
            tokenizer = HuggingFaceTokenizer(tokenizer=AutoTokenizer.from_pretrained(model_name),
                                             max_tokens=max_tokens)
        if chunker is None:
            from docling.chunking import HierarchicalChunker, HybridChunker
            chunker = (HybridChunker(tokenizer=tokenizer, merge_peers=True)
                       if strategy == "hybrid" else HierarchicalChunker())
        self._strategy = strategy
        self._tokenizer = tokenizer
        self._chunker = chunker
        self._max_tokens = max_tokens

    def chunk(self, document, document_id: str, source: str) -> list[DocumentChunk]:
        chunks = []
        for index, native in enumerate(self._chunker.chunk(dl_doc=document)):
            text = native.text
            if not text.strip():
                continue
            contextual = self._chunker.contextualize(native)
            count = self._tokenizer.count_tokens(contextual)
            if count > self._max_tokens:
                raise ValueError(f"{self._strategy} chunk {index} exceeds token budget: {count} > {self._max_tokens}")
            items = native.meta.doc_items
            provenance = tuple(dict.fromkeys(
                DocumentProvenance(p.page_no, p.bbox.l, p.bbox.t, p.bbox.r,
                                   p.bbox.b, str(p.bbox.coord_origin.value))
                for item in items for p in getattr(item, "prov", ())
            ))
            labels = {str(getattr(item.label, "value", item.label)) for item in items}
            section = " / ".join(native.meta.headings or []) or None
            element_id = ",".join(str(item.self_ref) for item in items) or None
            identity = json.dumps([document_id, self._strategy, index, text, contextual,
                                   element_id, section, sorted(labels), count,
                                   [asdict(p) for p in provenance]], sort_keys=True)
            chunks.append(DocumentChunk(
                chunk_id=hashlib.sha256(identity.encode()).hexdigest(),
                document_id=document_id, source=source, text=text,
                chunk_index=index, token_count=count,
                page=provenance[0].page if provenance else None,
                element_id=element_id, element_type=next(iter(labels)) if len(labels) == 1 else "mixed",
                section=section, provenance=provenance, embedding_text=contextual,
            ))
        return chunks
