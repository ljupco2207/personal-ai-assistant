from dataclasses import dataclass
from ..routing.routing_request import PrivacyLevel, RoutingRequirements

@dataclass(frozen=True)
class AgentModelPolicy:
    requirements: RoutingRequirements = RoutingRequirements()

    def for_request(self, request):
        # The configured policy is a ceiling; request metadata can only tighten it.
        order = {PrivacyLevel.PUBLIC: 0, PrivacyLevel.INTERNAL: 1, PrivacyLevel.PRIVATE: 2, PrivacyLevel.UNKNOWN: 3}
        privacy = max((self.requirements.privacy, PrivacyLevel(request.privacy or 'unknown')), key=order.__getitem__)
        return RoutingRequirements(privacy, self.requirements.authorized_cloud_models,
                                   self.requirements.minimum_quality, self.requirements.capabilities)
