import asyncio
from contextlib import aclosing
from ..capstone.exceptions import ProviderError, ProviderConnectionError
from ..capstone.observability import log_event, record_answer_model
from ..multi_agent.recovery import FallbackPolicy
from ..multi_agent.reliability import CircuitBreaker, CircuitOpenError
from .routing_request import RoutingRequirements
from .routing_policy import authorized
from .provider_failure_classifier import ProviderFailureClassifier

class HybridProvider:
    """Opt-in text/structured/stream adapter. Requirements cover every message."""
    def __init__(self, router, requirements=RoutingRequirements(), *, policy=FallbackPolicy(max_attempts=2, timeout_seconds=150), breakers=None):
        if not isinstance(requirements, RoutingRequirements):
            raise TypeError('Trusted routing requirements required')
        self.router = router
        self._requirements = requirements
        self.policy = policy
        self.classifier = ProviderFailureClassifier()
        self.breakers = breakers if breakers is not None else {}

    def _eligible(self, binding):
        return authorized(binding.profile, self._requirements) and self.router.healthy(binding)

    def _log(self, binding, event, **fields):
        log_event(event, model=binding.profile.candidate.name, **fields)

    async def _execute(self, messages, capability, operation, schema=None):
        snapshot = tuple(messages)
        candidates = self.router.rank(snapshot, self._requirements, capability, schema=schema)
        last = None
        attempts = 0
        try:
            async with asyncio.timeout(self.policy.timeout_seconds):
                for binding in candidates:
                    if attempts >= self.policy.max_attempts:
                        break
                    if not self._eligible(binding):
                        continue
                    attempts += 1
                    self._log(binding, 'model_routing_attempt')
                    breaker = self.breakers.setdefault(binding.profile.candidate.name, CircuitBreaker(classifier=self.classifier))
                    try:
                        return await breaker.execute(lambda: operation(binding.provider, list(snapshot)))
                    except (ProviderError, CircuitOpenError) as error:
                        if not isinstance(error, CircuitOpenError) and not self.classifier.permits_fallback(error):
                            raise
                        last = error
                        self._log(binding, 'model_routing_failed', error_code=type(error).__name__)
        except TimeoutError as error:
            raise ProviderConnectionError('Hybrid inference deadline exceeded') from error
        raise ProviderError('No eligible successful model') from last

    async def generate(self, messages):
        result = await self._execute(messages, 'text', lambda p, m: p.generate(m))
        record_answer_model(result.model_name)
        return result

    async def generate_structured(self, messages, response_model):
        return await self._execute(messages, 'structured', lambda p, m: p.generate_structured(m, response_model), response_model.model_json_schema())

    async def stream(self, messages):
        snapshot = tuple(messages)
        candidates = self.router.rank(snapshot, self._requirements, 'streaming')
        deadline = asyncio.get_running_loop().time() + self.policy.timeout_seconds
        attempts = 0
        last = None
        for binding in candidates:
            if attempts >= self.policy.max_attempts:
                break
            if not self._eligible(binding):
                continue
            attempts += 1
            emitted = False
            self._log(binding, 'model_routing_attempt')
            try:
                async with aclosing(binding.provider.stream(list(snapshot))) as upstream:
                    while True:
                        try:
                            async with asyncio.timeout_at(deadline):
                                chunk = await anext(upstream)
                        except StopAsyncIteration:
                            return
                        if chunk:
                            emitted = True
                            yield chunk
            except TimeoutError as error:
                raise ProviderConnectionError('Hybrid inference deadline exceeded') from error
            except ProviderError as error:
                self._log(binding, 'model_routing_failed', error_code=type(error).__name__)
                if emitted or not self.classifier.permits_fallback(error):
                    raise
                last = error
        raise ProviderError('No eligible successful model') from last
