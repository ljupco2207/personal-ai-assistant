import re
from .agent_config import AgentConfig
from .agent_request import AgentRequest
from .agent_role import AgentRole
from .routing_decision import RoutingDecision


class RuleBasedRouter:
    # Narrow rules: ambiguous requests are left to the next router.
    RULES = (
        (AgentRole.REVIEW, r'^(review|audit)\b'),
        (AgentRole.CODING, r'^(implement|write code|fix code)\b'),
        (AgentRole.RESEARCH, r'^(research|explain|investigate)\b'),
        (AgentRole.TASK, r'^(create a reminder|remind me)\b'),
        (AgentRole.GENERAL, r'^(hello|hi|hey)[!.? ]*$'),
    )

    async def route(self, request: AgentRequest,
                    candidates: tuple[AgentConfig, ...]) -> RoutingDecision | None:
        task = request.task.strip().lower()
        if re.search(r'\b(and|then|also)\b', task):
            return None
        for role, pattern in self.RULES:
            if re.search(pattern, task):
                matches = [c for c in candidates if c.role == role]
                if len(matches) == 1:
                    return RoutingDecision(matches[0].name, 'rule', f'Matched {role.value} rule')
        return None
