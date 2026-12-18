from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from personal_ai_assistant.integrations.docling.chunking import DoclingChunker


def adapter(count=5):
    bbox = NS(l=1, t=4, r=3, b=2, coord_origin=NS(value="BOTTOMLEFT"))
    items = [NS(label="text", self_ref=f"#/texts/{i}", prov=[NS(page_no=i+1, bbox=bbox)]) for i in range(2)]
    native = NS(text="Original", meta=NS(doc_items=items, headings=["Section"]))
    chunker = Mock()
    chunker.chunk.return_value = [native, native]
    chunker.contextualize.return_value = "Section\nOriginal"
    tokenizer = Mock()
    tokenizer.count_tokens.return_value = count
    return DoclingChunker(tokenizer=tokenizer, chunker=chunker, max_tokens=10)


def test_context_and_provenance():
    chunks = adapter().chunk(object(), "id", "source")
    assert chunks[0].text == "Original"
    assert chunks[0].embedding_text == "Section\nOriginal"
    assert [p.page for p in chunks[0].provenance] == [1, 2]
    assert chunks[0].chunk_id != chunks[1].chunk_id
    assert chunks[0].token_count == 5


def test_budget_rejected():
    with pytest.raises(ValueError, match="exceeds token budget"):
        adapter(11).chunk(object(), "id", "source")
