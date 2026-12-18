
from dataclasses import dataclass

from personal_ai_assistant.rag.corrective_retriever import RetrievalAttempt
from personal_ai_assistant.rag.evidence_evaluator import EvidenceStatus

from personal_ai_assistant.rag.context_builder import (
    SourceReference,
)


@dataclass(frozen=True)
class RAGResponse:

    answer: str

    sources: tuple[SourceReference, ...]

    cited_sources: tuple[SourceReference, ...]

    invalid_citation_ids: tuple[int, ...]

    input_tokens: int = 0

    output_tokens: int = 0

    context_text: str = ""
    evidence_status: EvidenceStatus | None = None
    retrieval_attempts: tuple[RetrievalAttempt, ...] = ()
    retrieval_stop_reason: str | None = None

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def has_sources(self) -> bool:
        return bool(self.sources)

    @property
    def has_citations(self) -> bool:
        return bool(self.cited_sources)

    @property
    def has_invalid_citations(self) -> bool:
        return bool(self.invalid_citation_ids)
