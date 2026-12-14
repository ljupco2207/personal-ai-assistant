"""Opt-in pre-execution boundary; identity and policies must come from trusted code."""
import json
from dataclasses import dataclass
from typing import Callable, Protocol, Any
from personal_ai_assistant.capstone.tool_permissions import ToolPermissionPolicy

class Backend(Protocol):
    async def execute(self, name: str, arguments: dict) -> Any: ...

@dataclass(frozen=True)
class SecurityContext:
    principal: str
    agent: str
    resources: frozenset[str]

@dataclass(frozen=True)
class ToolRule:
    agents: frozenset[str]
    validate: Callable[[dict], bool]
    resource: Callable[[dict], str]

@dataclass(frozen=True)
class AuditEvent:
    allowed: bool
    reason: str

class SecurityDenied(PermissionError):
    pass

class SecurityGateway:
    def __init__(self, backend: Backend, policy: ToolPermissionPolicy,
                 rules: dict[str, ToolRule], audit: Callable[[AuditEvent], None]):
        self._backend, self._policy = backend, policy
        self._rules, self._audit = rules.copy(), audit

    def authorize(self, context: SecurityContext, name: str, arguments: dict):
        reason = 'validation_failed'
        try:
            if not isinstance(context, SecurityContext) or not context.principal or not context.agent:
                reason = 'missing_identity'
                raise ValueError()
            rule = self._rules.get(name)
            if rule is None or not self._policy.is_allowed(name) or context.agent not in rule.agents:
                reason = 'tool_denied'
                raise ValueError()
            if not isinstance(arguments, dict):
                raise ValueError()
            snapshot = json.dumps(arguments, allow_nan=False, sort_keys=True)
            if rule.validate(json.loads(snapshot)) is not True:
                raise ValueError()
            resource = rule.resource(json.loads(snapshot))
            if not isinstance(resource, str) or not resource or resource not in context.resources:
                reason = 'resource_denied'
                raise ValueError()
        except Exception:
            self._audit(AuditEvent(False, reason))
            raise SecurityDenied(reason) from None
        self._audit(AuditEvent(True, 'authorized'))
        return json.loads(snapshot)

    async def execute(self, context: SecurityContext, name: str, arguments: dict):
        return await self._backend.execute(name, self.authorize(context, name, arguments))
