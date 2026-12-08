from dataclasses import dataclass
from typing import Protocol
from .evaluation_case import EvaluationCase

@dataclass(frozen=True)
class ExecutionOutput:
    text: str
    tools: tuple[str, ...] = ()

    def __post_init__(self):
        if not isinstance(self.text, str) or not isinstance(self.tools, tuple) or any(not isinstance(t, str) for t in self.tools):
            raise ValueError('Invalid execution output')

class EvaluationTarget(Protocol):
    async def __call__(self, case: EvaluationCase) -> ExecutionOutput: ...
