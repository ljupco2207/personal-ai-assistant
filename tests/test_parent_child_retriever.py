from dataclasses import replace
import pytest
from personal_ai_assistant.rag.document import DocumentChunk, DocumentProvenance
from personal_ai_assistant.rag.parent_child_chunker import build_parent_groups
from personal_ai_assistant.rag.parent_document_store import SQLiteParentDocumentStore
from personal_ai_assistant.rag.parent_child_retriever import ParentChildRetriever
from personal_ai_assistant.rag.vector_store import SearchResult

def child(i, **kw):
    return replace(DocumentChunk(str(i), 'doc', 'report.pdf', f'Text {i}', i, 100, page=1, section='Tables'), **kw)

class Retriever:
    def __init__(self, children): self.children = children
    def retrieve(self, query, k): return [SearchResult(c, 1/(i+1)) for i,c in enumerate(self.children[:k])]

def test_grouping():
    groups = build_parent_groups([child(1), child(2), child(3)], 200)
    assert [g.child_ids for g in groups] == [('1','2'), ('3',)]
    assert groups[0].parent.text == 'Text 1\n\nText 2'

def test_page_boundary():
    assert len(build_parent_groups([child(1), child(2,page=2)])) == 2

def test_document_boundary():
    assert len(build_parent_groups([child(1), child(2,document_id='other')])) == 2

def test_duplicate():
    with pytest.raises(ValueError): build_parent_groups([child(1), child(1)])

def test_persistence_and_provenance(tmp_path):
    p = DocumentProvenance(1,0,0,1,1,'TOPLEFT')
    c = child(1,provenance=(p,))
    store = SQLiteParentDocumentStore(tmp_path/'parents.db')
    store.replace_all(build_parent_groups([c]))
    assert SQLiteParentDocumentStore(store.path).get_parent(c).provenance == (p,)
    store.replace_all([])
    assert store.get_parent(c) is None

def test_rank_and_dedup(tmp_path):
    a,b,c = child(1),child(2),child(3,page=2)
    store = SQLiteParentDocumentStore(tmp_path/'parents.db')
    store.replace_all(build_parent_groups([a,b,c]))
    results = ParentChildRetriever(Retriever([b,a,c]),store).retrieve('tables')
    assert len(results)==2 and results[0].score==1 and results[1].score==1/3

def test_budget(tmp_path):
    a,b,c = child(1),child(2),child(3,page=2)
    store = SQLiteParentDocumentStore(tmp_path/'parents.db')
    store.replace_all(build_parent_groups([a,b,c]))
    results = ParentChildRetriever(Retriever([a,b,c]),store,max_context_tokens=100).retrieve('tables')
    assert len(results)==1 and results[0].chunk.page==2

def test_missing_parent(tmp_path):
    c=child(1)
    store=SQLiteParentDocumentStore(tmp_path/'parents.db')
    assert ParentChildRetriever(Retriever([c]),store).retrieve('tables')[0].chunk==c

def test_scope_mismatch(tmp_path):
    c=child(1)
    store=SQLiteParentDocumentStore(tmp_path/'parents.db')
    store.replace_all(build_parent_groups([c]))
    with pytest.raises(ValueError): store.get_parent(replace(c,document_id='other'))
