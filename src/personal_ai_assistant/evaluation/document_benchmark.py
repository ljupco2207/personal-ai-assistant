"""Stable labeled evidence units for comparing different chunking strategies."""
import re
import unicodedata
from dataclasses import dataclass

from personal_ai_assistant.evaluation.evaluation_dataset import EvaluationSample, EvaluationDataset
from personal_ai_assistant.rag.document import DocumentChunk


def normalize(text: str) -> str:
    # Treat punctuation and whitespace consistently; tolerate PDF line wraps.
    return ' '.join(re.findall(r'\w+', unicodedata.normalize('NFKC', text).casefold()))


@dataclass(frozen=True)
class EvidenceLabel:
    """One graded source-page unit; all anchors must occur in the retrieved text."""
    page: int
    grade: int
    anchors: tuple[str, ...]

    def __post_init__(self):
        if type(self.page) is not int or self.page < 1 or type(self.grade) is not int or not 1 <= self.grade <= 3:
            raise ValueError('Invalid evidence page or grade')
        if not self.anchors or any(not normalize(a) for a in self.anchors):
            raise ValueError('Evidence anchors required')

    @property
    def key(self) -> str:
        return f'page:{self.page}'

    def matches(self, chunk: DocumentChunk) -> bool:
        # A cross-page chunk may contain a relevant passage. Page membership
        # comes from provenance, not the filename or embedding-text headings.
        pages = {p.page for p in chunk.provenance}
        if chunk.page is not None:
            pages.add(chunk.page)
        text = f' {normalize(chunk.text)} '
        return self.page in pages and all(f' {normalize(anchor)} ' in text for anchor in self.anchors)


@dataclass(frozen=True)
class DocumentBenchmarkCase:
    query: str
    category: str
    expected_answer: str | None
    labels: tuple[EvidenceLabel, ...] = ()

    def __post_init__(self):
        if not self.query.strip() or not self.category.strip():
            raise ValueError('Invalid benchmark case')
        if len({label.page for label in self.labels}) != len(self.labels):
            raise ValueError('Use one evidence unit per page per question')
        if bool(self.labels) != bool(self.expected_answer and self.expected_answer.strip()):
            raise ValueError('Answerable cases require evidence labels and a reference answer')

    @property
    def sample(self) -> EvaluationSample:
        return EvaluationSample(self.query, {label.key: label.grade for label in self.labels},
                                self.category, self.expected_answer)

    def evidence_id(self, chunk: DocumentChunk, document_id: str) -> str:
        # Do not award credit for content from another corpus. A rank position
        # can match at most one canonical unit. Use physical page order, not
        # the relevance grade, if a chunk spans multiple labeled pages.
        if chunk.document_id != document_id:
            return f'other:{chunk.chunk_id}'
        for label in sorted(self.labels, key=lambda label: label.page):
            if label.matches(chunk):
                return label.key
        return f'unlabeled:{chunk.chunk_id}'

    def missing_labels(self, chunks: list[DocumentChunk], document_id: str) -> tuple[str, ...]:
        return tuple(label.key for label in self.labels if not any(
            c.document_id == document_id and label.matches(c) for c in chunks))


@dataclass(frozen=True)
class DocumentBenchmark:
    name: str
    cases: tuple[DocumentBenchmarkCase, ...]

    def __post_init__(self):
        if not self.name.strip() or not self.cases:
            raise ValueError('Benchmark requires a name and cases')
        if len({c.query for c in self.cases}) != len(self.cases):
            raise ValueError('Duplicate benchmark questions')

    @property
    def dataset(self) -> EvaluationDataset:
        return EvaluationDataset(self.name, tuple(case.sample for case in self.cases))

    def limited(self, limit: int | None) -> 'DocumentBenchmark':
        if limit is None:
            return self
        if type(limit) is not int or limit <= 0:
            raise ValueError('Invalid benchmark limit')
        return DocumentBenchmark(self.name, self.cases[:limit])

    def missing_labels(self, chunks: list[DocumentChunk], document_id: str) -> dict[str, tuple[str, ...]]:
        return {case.query: missing for case in self.cases
                if (missing := case.missing_labels(chunks, document_id))}
