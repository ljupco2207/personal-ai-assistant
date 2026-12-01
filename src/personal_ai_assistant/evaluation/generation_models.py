
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field


@dataclass(frozen=True)
class GenerationSample:
    query: str
    context: str
    answer: str
    expected_answer: str | None = None
    is_answerable: bool = True
    available_source_ids: tuple[int, ...] = ()
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0

    def __post_init__(self) -> None:
        if not self.query.strip():
            raise ValueError("Query must not be empty")

        if not self.answer.strip():
            raise ValueError("Answer must not be empty")


class MetricScore(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True
    )

    score: float = Field(ge=0.0, le=1.0)
    explanation: str = Field(min_length=1)


class JudgeResult(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True
    )

    faithfulness: MetricScore | None
    correctness: MetricScore | None
    relevance: MetricScore
    completeness: MetricScore | None
    citation_support: MetricScore | None
    abstained: bool


@dataclass(frozen=True)
class DeterministicMetrics:
    cited_source_ids: tuple[int, ...]
    invalid_source_ids: tuple[int, ...]
    citation_validity: float | None
    has_citations: bool
    input_tokens: int
    output_tokens: int
    latency_ms: float

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass(frozen=True)
class GenerationEvaluationResult:
    query: str
    deterministic: DeterministicMetrics
    judge: JudgeResult
    correct_abstention: bool
