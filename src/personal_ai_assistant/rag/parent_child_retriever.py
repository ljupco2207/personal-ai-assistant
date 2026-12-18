from personal_ai_assistant.rag.retriever import Retriever
from personal_ai_assistant.rag.parent_document_store import ParentDocumentStore
from personal_ai_assistant.rag.vector_store import SearchResult

class ParentChildRetriever:
    """Expand ranked child matches within a source-token budget."""
    def __init__(self, retriever: Retriever, store: ParentDocumentStore, *, candidate_k: int = 20, max_context_tokens: int = 4000):
        if min(candidate_k, max_context_tokens) <= 0:
            raise ValueError('Limits must be positive')
        self.retriever, self.store = retriever, store
        self.candidate_k, self.max_context_tokens = candidate_k, max_context_tokens

    def retrieve(self, query: str, k: int = 5) -> list[SearchResult]:
        if k <= 0 or not query.strip():
            raise ValueError('Invalid retrieval request')
        results = []
        seen = set()
        remaining = self.max_context_tokens
        for match in self.retriever.retrieve(query, max(k, self.candidate_k)):
            parent = self.store.get_parent(match.chunk)
            if parent is not None and (parent.document_id, parent.source, parent.page, parent.section) != (match.chunk.document_id, match.chunk.source, match.chunk.page, match.chunk.section):
                raise ValueError('Parent scope mismatch')
            chunk = parent or match.chunk
            if chunk.chunk_id in seen or not 0 < chunk.token_count <= remaining:
                continue
            results.append(SearchResult(chunk, match.score))
            seen.add(chunk.chunk_id)
            remaining -= chunk.token_count
            if len(results) == k:
                break
        return results
