from dataclasses import replace
from ..routing.routing_request import PrivacyLevel, RoutingRequirements

_ORDER = {PrivacyLevel.PUBLIC: 0, PrivacyLevel.INTERNAL: 1,
          PrivacyLevel.PRIVATE: 2, PrivacyLevel.UNKNOWN: 3}

def restrict(requirements: RoutingRequirements, *levels: PrivacyLevel) -> RoutingRequirements:
    privacy = max((requirements.privacy, *levels), key=_ORDER.__getitem__)
    return replace(requirements, privacy=privacy,
                   authorized_cloud_models=(frozenset() if privacy in (PrivacyLevel.PRIVATE, PrivacyLevel.UNKNOWN)
                                            else requirements.authorized_cloud_models))
