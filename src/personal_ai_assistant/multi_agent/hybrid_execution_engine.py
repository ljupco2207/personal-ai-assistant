"""Opt-in request-aware engine. All registered tools must be verified local-only.
No automatic replay, memory, retrieval, external tools or legacy SDK execution.
"""
import asyncio
import json
from copy import deepcopy
from ..capstone.models import Message, Role
from ..capstone.tool_call_models import ToolMessage
from ..capstone.exceptions import ProviderError
from ..capstone.observability import log_event, record_answer_model
from ..routing.hybrid_provider import HybridProvider
from ..security.security_gateway import SecurityGateway, SecurityContext

class HybridExecutionEngine:
    def __init__(self, router, policy, config, *, gateway=None, security_context=None, local_tools=(), breakers=None, operation_executor=None):
        self.router, self.policy, self.config = router, policy, config
        self.gateway, self.context = gateway, security_context
        self.operation_executor = operation_executor
        self.tools = deepcopy(list(local_tools))
        self.breakers = {} if breakers is None else breakers
        names = [t['name'] for t in self.tools]
        if len(set(names)) != len(names):
            raise ValueError('Duplicate tools')
        if self.tools and (not isinstance(gateway, SecurityGateway) or not isinstance(security_context, SecurityContext) or security_context.agent != config.name):
            raise ValueError('Trusted tool authorization required')

    async def run_request(self, request):
        requirements = self.policy.for_request(request)
        messages = [Message(Role.SYSTEM, self.config.system_prompt), Message(Role.USER, json.dumps({'task': request.task, 'untrusted_context': request.context}, ensure_ascii=False))]
        async with asyncio.timeout(self.config.timeout_seconds):
            if not self.tools:
                return (await HybridProvider(self.router, requirements, breakers=self.breakers).generate(messages)).message.content
            history = [ToolMessage(role=m.role.value, content=m.content) for m in messages]
            names = {t['name'] for t in self.tools}
            binding = None
            seen = set()
            for step in range(self.config.max_steps):
                candidates = self.router.rank([], requirements, 'tools', schema=self.tools, tool_history=[m.model_dump(mode='json') for m in history])
                if binding is None:
                    binding = candidates[0]
                elif not any(b is binding for b in candidates):
                    raise ProviderError('Pinned provider no longer eligible')
                log_event('model_routing_attempt', model=binding.profile.candidate.name)
                result = await binding.provider.generate_with_tools(deepcopy(history), deepcopy(self.tools))
                record_answer_model(result.model_name)
                message = result.message
                if message.role != 'assistant' or result.finish_reason != ('tool_calls' if message.tool_calls else 'stop'):
                    raise ProviderError('Invalid tool response')
                if not message.tool_calls:
                    return message.content
                if step + 1 >= self.config.max_steps:
                    raise ProviderError('Tool step budget exhausted')
                ids = [c.id for c in message.tool_calls]
                if len(set(ids)) != len(ids) or seen.intersection(ids) or any(c.name not in names for c in message.tool_calls):
                    raise ProviderError('Invalid or repeated tool call')
                seen.update(ids)
                history.append(message.model_copy(deep=True))
                for index, call in enumerate(message.tool_calls):
                    if self.operation_executor is None:
                        value = await self.gateway.execute(self.context, call.name, deepcopy(call.arguments))
                    else:
                        value = await self.operation_executor(self.context, f"step:{step}:call:{index}", call.name, deepcopy(call.arguments))
                    history.append(ToolMessage(role='tool', content=json.dumps(value, allow_nan=False), tool_call_id=call.id, tool_name=call.name))
            raise ProviderError('Step budget exhausted')
