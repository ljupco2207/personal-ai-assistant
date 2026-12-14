"""Live local inference with synthetic, in-memory tool effects and durable records."""
import argparse
import asyncio
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import httpx
from personal_ai_assistant.application import build_application, ScopedSession, ApplicationRequest, ExecutionContext, ExecutionMode
from personal_ai_assistant.application.durable_execution import DurableToolGateway
from personal_ai_assistant.capstone.storage import JSONConversationStorage
from personal_ai_assistant.capstone.ollama_provider import OllamaProvider
from personal_ai_assistant.capstone.ollama_config import OllamaConfig
from personal_ai_assistant.capstone.operation_store import OperationStore
from personal_ai_assistant.capstone.idempotency_executor import IdempotencyExecutor
from personal_ai_assistant.capstone.tool_permissions import ToolPermission, ToolPermissionPolicy
from personal_ai_assistant.capstone.exceptions import ProviderError
from personal_ai_assistant.security.security_gateway import ToolRule
from personal_ai_assistant.multi_agent.persistence import SQLiteStore
from personal_ai_assistant.routing import ModelBinding, ModelProfile, ModelLocation, RoutingRequirements, PrivacyLevel
from personal_ai_assistant.multi_agent.optimization import ModelCandidate, ModelPricing
from personal_ai_assistant.memory.context_budget import ContextBudget


class Backend:
    def __init__(self):
        self.calls = 0

    async def execute(self, name, arguments):
        self.calls += 1
        print('TOOL EXECUTED:', name, arguments)
        return arguments['value']


class LocalProvider(OllamaProvider):
    calls = 0

    async def generate_with_tools(self, history, tools):
        self.calls += 1
        return await super().generate_with_tools(history, tools)


class CloudSentinel:
    calls = 0

    async def generate(self, messages):
        self.calls += 1
        raise AssertionError('Unexpected cloud invocation')

    async def generate_with_tools(self, history, tools):
        self.calls += 1
        raise AssertionError('Unexpected cloud invocation')


async def main(scenario):
    with TemporaryDirectory() as directory:
        path = Path(directory)
        async with httpx.AsyncClient(timeout=120, trust_env=False) as client:
            cfg = OllamaConfig(temperature=0.0, base_url='http://127.0.0.1:11435' if scenario == 'failure' else 'http://127.0.0.1:11434')
            local, cloud, backend = LocalProvider(client, cfg), CloudSentinel(), Backend()
            storage = JSONConversationStorage(path / 'history.json')

            def binding(name, provider, location, quality):
                return ModelBinding(ModelProfile(ModelCandidate(name, frozenset({'text', 'tools'}), quality, ModelPricing(Decimal(0), Decimal(0))), location, ContextBudget(4096, 512, 256)), provider)

            def tools(principal, session, workflow):
                if principal != 'alice':
                    raise PermissionError('Unexpected principal')
                gateway = DurableToolGateway(backend, ToolPermissionPolicy({'write': ToolPermission.AUTO}), {'write': ToolRule(frozenset({'general'}), lambda a: set(a) == {'value'} and type(a['value']) is int and a['value'] == 42, lambda a: 'resource')}, lambda event: print('AUDIT:', event), IdempotencyExecutor(OperationStore(path / 'operations.db')), session_id=session, workflow_id=workflow)
                schema = {'name': 'write', 'description': 'Record the integer 42 exactly once in the demo backend.', 'input_schema': {'type': 'object', 'properties': {'value': {'type': 'integer', 'enum': [42]}}, 'required': ['value'], 'additionalProperties': False}}
                return gateway, frozenset({'resource'}), [schema]

            def app():
                return build_application([binding(cfg.model, local, ModelLocation.LOCAL, .5), binding('cloud-sentinel', cloud, ModelLocation.CLOUD, .9)], {'s': ScopedSession('alice', storage)}, workflow_store=SQLiteStore(path / 'workflow.db'), durable_tools=tools)

            def context():
                return ExecutionContext(uuid4().hex, 'alice', asyncio.get_running_loop().time() + 150, RoutingRequirements(PrivacyLevel.PUBLIC, frozenset({'cloud-sentinel'}), .8 if scenario == 'quality' else .4))

            request = ApplicationRequest('Call the write tool exactly once with integer value 42. After receiving its result, answer with the result and do not call any more tools.', 's', ExecutionMode.AGENT, 'job')
            try:
                result = await app().execute(request, context())
            except ProviderError as exc:
                print('INITIAL REJECTED:', exc)
                if scenario == 'success':
                    raise
            else:
                print('RESULT:', result.content)
                assert scenario == 'success', 'Expected rejection'
            before = (local.calls, backend.calls, cloud.calls)
            try:
                await app().execute(request, context())
            except ProviderError as exc:
                print('REOPEN BLOCKED:', exc)
            else:
                raise AssertionError('Unexpected workflow replay')
            assert before == (local.calls, backend.calls, cloud.calls)
            assert cloud.calls == 0
            assert backend.calls == (1 if scenario == 'success' else 0)
            assert local.calls >= 2 if scenario == 'success' else local.calls == (0 if scenario == 'quality' else 1)
            assert not await storage.load()
            print('LOCAL CALLS:', local.calls, 'BACKEND CALLS:', backend.calls, 'CLOUD CALLS:', cloud.calls)
            print('PASS:', scenario)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--scenario', choices=['success', 'quality', 'failure'], default='success')
    asyncio.run(main(parser.parse_args().scenario))
