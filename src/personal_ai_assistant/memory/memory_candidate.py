from pydantic import BaseModel, ConfigDict, Field

from personal_ai_assistant.memory.memory_type import (
    MemoryType,
)


class MemoryCandidate(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        frozen=True,
    )

    memory_type: MemoryType

    key: str = Field(
        min_length=1,
        max_length=100,
        pattern=r"^[a-z][a-z0-9_]*$",
    )

    content: str = Field(
        min_length=1,
        max_length=1000,
    )

    evidence: str = Field(
        min_length=1,
        max_length=2000,
    )

    importance: float = Field(
        ge=0.0,
        le=1.0,
    )

    confidence: float = Field(
        ge=0.0,
        le=1.0,
    )


class MemoryExtractionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidates: list[MemoryCandidate] = Field(
        default_factory=list,
        max_length=10,
    )