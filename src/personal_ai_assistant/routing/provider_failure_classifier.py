from ..capstone.exceptions import ProviderConnectionError, ProviderServerError, ProviderQueueFullError, ProviderQueueTimeoutError
from ..multi_agent.reliability import FailureClassifier, FailureKind

class ProviderFailureClassifier(FailureClassifier):
    def classify(self, error):
        if isinstance(error, (ProviderQueueFullError, ProviderQueueTimeoutError)):
            return FailureKind.UNKNOWN
        if isinstance(error, (ProviderConnectionError, ProviderServerError)):
            return FailureKind.TRANSIENT
        return super().classify(error)

    def permits_fallback(self, error):
        return isinstance(error, (ProviderConnectionError, ProviderServerError, ProviderQueueFullError))
