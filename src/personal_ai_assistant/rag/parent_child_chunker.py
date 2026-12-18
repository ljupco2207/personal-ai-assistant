"""Build bounded parent contexts from ordered source chunks."""
import hashlib
from dataclasses import dataclass, replace
from personal_ai_assistant.rag.document import DocumentChunk

@dataclass(frozen=True)
class ParentGroup:
    parent: DocumentChunk
    child_ids: tuple[str, ...]


def build_parent_groups(children: list[DocumentChunk], max_tokens: int = 600) -> list[ParentGroup]:
    if max_tokens <= 0:
        raise ValueError('max_tokens must be positive')
    groups: list[ParentGroup] = []
    pending: list[DocumentChunk] = []
    seen: set[str] = set()
    def scope(c):
        return c.document_id, c.source, c.page, c.section
    def flush():
        if not pending:
            return
        ids = tuple(c.chunk_id for c in pending)
        identity = hashlib.sha256(repr(ids).encode()).hexdigest()
        parent = replace(pending[0], chunk_id='parent:'+identity,
                         text='\n\n'.join(c.text for c in pending),
                         token_count=sum(c.token_count for c in pending),
                         element_id=None, element_type=None, embedding_text=None,
                         provenance=tuple(dict.fromkeys(p for c in pending for p in c.provenance)))
        groups.append(ParentGroup(parent, ids))
        pending.clear()
    for child in children:
        if child.chunk_id in seen or not 0 < child.token_count <= max_tokens:
            raise ValueError('Duplicate child or invalid child token count')
        seen.add(child.chunk_id)
        if pending and (scope(child) != scope(pending[0]) or sum(c.token_count for c in pending)+child.token_count > max_tokens):
            flush()
        pending.append(child)
    flush()
    return groups
