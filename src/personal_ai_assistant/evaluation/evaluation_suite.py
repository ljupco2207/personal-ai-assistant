from dataclasses import dataclass
from .evaluation_case import EvaluationCase

@dataclass(frozen=True)
class EvaluationSuite:
    cases: tuple[EvaluationCase, ...]
    version: str = '1'

    def __post_init__(self):
        if not isinstance(self.version, str) or not self.version.strip():
            raise ValueError('Version must not be blank')
        if not isinstance(self.cases, tuple) or not self.cases or any(not isinstance(c, EvaluationCase) for c in self.cases):
            raise ValueError('A nonempty tuple of cases is required')
        if len({c.id for c in self.cases}) != len(self.cases):
            raise ValueError('Duplicate case ID')

    def filter(self, *, category: str | None = None, tag: str | None = None):
        return tuple(c for c in self.cases if (category is None or c.category == category) and (tag is None or tag in c.tags))
