from dataclasses import dataclass
from enum import Enum
import math

class PrivacyLevel(str, Enum):
    UNKNOWN = 'unknown'
    PRIVATE = 'private'
    INTERNAL = 'internal'
    PUBLIC = 'public'

@dataclass(frozen=True)
class RoutingRequirements:
    """Trusted authorization for the entire payload, not just the latest message."""
    privacy: PrivacyLevel = PrivacyLevel.UNKNOWN
    authorized_cloud_models: frozenset[str] = frozenset()
    minimum_quality: float = 0.0
    capabilities: frozenset[str] = frozenset()

    def __post_init__(self):
        if not isinstance(self.privacy, PrivacyLevel):
            raise ValueError('Invalid privacy level')
        for values in (self.authorized_cloud_models, self.capabilities):
            if not isinstance(values, frozenset) or any(not isinstance(v, str) or not v.strip() for v in values):
                raise ValueError('Expected immutable nonblank identifiers')
        if not math.isfinite(self.minimum_quality) or not 0 <= self.minimum_quality <= 1:
            raise ValueError('Invalid quality threshold')
