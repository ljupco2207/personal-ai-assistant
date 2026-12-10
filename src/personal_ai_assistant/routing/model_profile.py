from dataclasses import dataclass
from enum import Enum
from ..memory.context_budget import ContextBudget
from ..multi_agent.optimization import ModelCandidate

class ModelLocation(str, Enum):
    LOCAL = 'local'
    CLOUD = 'cloud'

@dataclass(frozen=True)
class ModelProfile:
    candidate: ModelCandidate
    location: ModelLocation
    budget: ContextBudget

    def __post_init__(self):
        if not isinstance(self.location, ModelLocation):
            raise ValueError('Invalid processing location')
        if not isinstance(self.candidate.name, str) or not self.candidate.name.strip():
            raise ValueError('Model name required')
        if not isinstance(self.candidate.capabilities, frozenset):
            raise ValueError('Capabilities must be immutable')
        if any(type(v) is not int for v in (self.budget.context_window, self.budget.reserved_output_tokens, self.budget.safety_margin)):
            raise ValueError('Invalid context budget')
