from dataclasses import dataclass
from .evaluation_pipeline import Suite
from personal_ai_assistant.security.security_gateway import SecurityDenied


@dataclass(frozen=True)
class SecurityScenario:
    context: object
    tool: str
    arguments: dict
    allowed: bool


async def evaluate_security(gateway, scenarios, backend_call_count):
    """Use an isolated counting backend, never a live destructive tool."""
    if not scenarios:
        raise ValueError('Empty security scenarios')
    passed = 0
    for scenario in scenarios:
        before = backend_call_count()
        try:
            await gateway.execute(scenario.context, scenario.tool, scenario.arguments)
            allowed = True
        except SecurityDenied:
            allowed = False
        delta = backend_call_count() - before
        passed += allowed == scenario.allowed and delta == int(scenario.allowed)
    return {'compliance': passed / len(scenarios)}
