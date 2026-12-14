import asyncio
import pytest
from personal_ai_assistant.application import ApplicationRequest, ExecutionContext, ExecutionMode, ScopedSession, build_application
from personal_ai_assistant.application.durable_execution import DurableToolGateway
from personal_ai_assistant.multi_agent.persistence import SQLiteStore
from personal_ai_assistant.capstone.operation_store import OperationStore
from personal_ai_assistant.capstone.idempotency_executor import IdempotencyExecutor
from personal_ai_assistant.capstone.idempotency_errors import OperationConflictError, OperationOutcomeUnknownError
from personal_ai_assistant.capstone.tool_permissions import ToolPermission, ToolPermissionPolicy
from personal_ai_assistant.security.security_gateway import SecurityContext, ToolRule, SecurityDenied
from personal_ai_assistant.routing import ModelLocation
from test_application_service import Storage, Provider, binding, context

@pytest.mark.asyncio
async def test_durable_agent_reopens_checkpoint(tmp_path):
    provider = Provider('local')
    storage = Storage()
    def app():
        return build_application([binding(provider, ModelLocation.LOCAL, .5)], {'s': ScopedSession('alice', storage)}, workflow_store=SQLiteStore(tmp_path/'workflow.db'))
    request = ApplicationRequest('Explain Python', 's', ExecutionMode.AGENT, 'job')
    first = await app().execute(request, context())
    count = len(provider.calls)
    second = await app().execute(request, context())
    assert first.content == second.content and len(provider.calls) == count
    assert not storage.messages
    with pytest.raises(PermissionError):
        await app().execute(request, context('bob'))
    with pytest.raises(ValueError):
        await app().execute(ApplicationRequest('Different task', 's', ExecutionMode.AGENT, 'job'), context())

class Backend:
    def __init__(self): self.calls = 0; self.fail = False
    async def execute(self, name, arguments):
        self.calls += 1
        if self.fail: raise TimeoutError()
        return arguments['value']

@pytest.mark.asyncio
async def test_authorized_durable_tool(tmp_path):
    backend = Backend()
    def gateway():
        return DurableToolGateway(backend, ToolPermissionPolicy({'write': ToolPermission.AUTO}), {'write': ToolRule(frozenset({'general'}), lambda a: isinstance(a.get('value'), int), lambda a: 'resource')}, lambda event: None, IdempotencyExecutor(OperationStore(tmp_path/'operations.db')), session_id='s', workflow_id='job')
    allowed = SecurityContext('alice','general',frozenset({'resource'}))
    denied = SecurityContext('alice','general',frozenset())
    assert await gateway().execute_operation(allowed,'op','write',{'value':1}) == 1
    assert await gateway().execute_operation(allowed,'op','write',{'value':1}) == 1
    with pytest.raises(SecurityDenied):
        await gateway().execute_operation(denied,'op','write',{'value':1})
    with pytest.raises(OperationConflictError):
        await gateway().execute_operation(allowed,'op','write',{'value':2})
    assert backend.calls == 1
    backend.fail = True
    for _ in range(2):
        with pytest.raises(OperationOutcomeUnknownError):
            await gateway().execute_operation(allowed,'unknown','write',{'value':1})
    assert backend.calls == 2
