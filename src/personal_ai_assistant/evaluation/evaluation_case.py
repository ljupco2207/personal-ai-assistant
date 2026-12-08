"""Portable evaluation inputs and explicit expectations."""
from dataclasses import dataclass

@dataclass(frozen=True)
class EvaluationCase:
    id: str
    input: str
    expected_output: str | None = None
    expected_tool: str | None = None
    category: str = 'general'
    tags: tuple[str, ...] = ()

    def __post_init__(self):
        for value in (self.id, self.input, self.category):
            if not isinstance(value, str) or not value.strip():
                raise ValueError('ID, input and category must be nonempty strings')
        for value in (self.expected_output, self.expected_tool):
            if value is not None and not isinstance(value, str):
                raise ValueError('Expectations must be strings or None')
        if self.expected_tool is not None and not self.expected_tool.strip():
            raise ValueError('Tool name must not be blank')
        if not isinstance(self.tags, tuple) or any(not isinstance(t, str) or not t.strip() for t in self.tags):
            raise ValueError('Tags must be a tuple of nonempty strings')

    @property
    def request(self):
        return self.input

    @property
    def expected(self):
        return self.expected_output
