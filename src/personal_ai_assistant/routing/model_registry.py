from dataclasses import dataclass
from ..capstone.protocols import LLMProvider
from .model_profile import ModelProfile

@dataclass(frozen=True)
class ModelBinding:
    profile: ModelProfile
    provider: LLMProvider

    def __post_init__(self):
        for capability, method in [('text', 'generate'), ('streaming', 'stream'), ('structured', 'generate_structured'), ('tools', 'generate_with_tools')]:
            if capability in self.profile.candidate.capabilities and not callable(getattr(self.provider, method, None)):
                raise ValueError('Provider does not implement declared capability')

class ModelRegistry:
    def __init__(self, bindings):
        self._bindings = tuple(bindings)
        names = [b.profile.candidate.name for b in self._bindings]
        if len(set(names)) != len(names):
            raise ValueError('Duplicate model identifier')

    @property
    def bindings(self):
        return self._bindings
