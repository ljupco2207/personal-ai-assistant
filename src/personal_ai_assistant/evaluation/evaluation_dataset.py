
from dataclasses import dataclass


@dataclass(frozen=True)
class EvaluationSample:
    query: str
    relevance: dict[str, int]
    category: str = "general"
    expected_answer: str | None = None

    def __post_init__(self) -> None:
        if not self.query.strip():
            raise ValueError("Query must not be empty")

        for document_id, grade in self.relevance.items():
            if not document_id.strip():
                raise ValueError(
                    "Document identifier must not be empty"
                )

            if type(grade) is not int or not 0 <= grade <= 3:
                raise ValueError(
                    "Relevance grade must be between 0 and 3"
                )

    @property
    def relevant_documents(self) -> set[str]:
        return {
            document_id
            for document_id, grade in self.relevance.items()
            if grade > 0
        }

    @property
    def is_answerable(self) -> bool:
        return bool(self.relevant_documents)


@dataclass(frozen=True)
class EvaluationDataset:
    name: str
    samples: tuple[EvaluationSample, ...]

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Dataset name must not be empty")

        if not self.samples:
            raise ValueError("Dataset must not be empty")

    @property
    def answerable_samples(self) -> tuple[EvaluationSample, ...]:
        return tuple(
            sample
            for sample in self.samples
            if sample.is_answerable
        )

    @property
    def unanswerable_samples(self) -> tuple[EvaluationSample, ...]:
        return tuple(
            sample
            for sample in self.samples
            if not sample.is_answerable
        )
