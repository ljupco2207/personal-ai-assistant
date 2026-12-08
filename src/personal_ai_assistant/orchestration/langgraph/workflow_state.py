"""State schemas for deterministic graph demonstrations."""
import operator
from typing import Annotated, TypedDict


class SequentialState(TypedDict, total=False):
    request: str
    research: str
    code: str
    review: str


class ConditionalState(TypedDict, total=False):
    request: str
    attempts: int
    max_attempts: int
    pass_on_attempt: int
    code: str
    approved: bool
    status: str


class ParallelState(TypedDict, total=False):
    request: str
    findings: Annotated[list[str], operator.add]
    summary: str
