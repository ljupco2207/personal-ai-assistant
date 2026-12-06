import math
from dataclasses import dataclass

@dataclass(frozen=True)
class WorkflowConfig:
    max_delegations: int = 5
    timeout_seconds: float = 180.0

    def __post_init__(self) -> None:
        if type(self.max_delegations) is not int or self.max_delegations < 1:
            raise ValueError('Invalid delegation limit')
        if isinstance(self.timeout_seconds, bool) or not isinstance(self.timeout_seconds, (int, float)) or not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError('Invalid workflow timeout')
