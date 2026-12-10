from .model_profile import ModelLocation
from .routing_request import PrivacyLevel

def authorized(profile, requirements):
    return (profile.location is ModelLocation.LOCAL or (
        requirements.privacy in (PrivacyLevel.PUBLIC, PrivacyLevel.INTERNAL)
        and profile.candidate.name in requirements.authorized_cloud_models))
