from decimal import Decimal
import pytest
from test_application_service import Storage, Provider, context
from test_durable_application import Backend
from personal_ai_assistant.application import build_application, ScopedSession, ApplicationRequest, ExecutionMode
from personal_ai_assistant.application.durable_execution import DurableToolGateway
from personal_ai_assistant.capstone.operation_store import OperationStore
from personal_ai_assistant.capstone.idempotency_executor import IdempotencyExecutor
from personal_ai_assistant.capstone.tool_permissions import ToolPermission, ToolPermissionPolicy
from personal_ai_assistant.capstone.tool_call_models import ToolMessage, ToolCall, ToolGenerationResponse
from personal_ai_assistant.capstone.exceptions import ProviderError
from personal_ai_assistant.security.security_gateway import ToolRule
from personal_ai_assistant.multi_agent.persistence import SQLiteStore
from personal_ai_assistant.routing import ModelBinding, ModelProfile, ModelLocation
from personal_ai_assistant.multi_agent.optimization import ModelCandidate, ModelPricing
from personal_ai_assistant.memory.context_budget import ContextBudget

class ToolProvider(Provider):
    def __init__(self, name, fail=False):
        super().__init__(name)
        self.fail = fail

    async def generate_with_tools(self, history, tools):
        self.calls.append(history)
        if history[-1].role == 'tool':
            if self.fail:
                raise ProviderError('Injected failure after tool')
            return ToolGenerationResponse(message=ToolMessage(role='assistant', content='42'), model_name=self.name, finish_reason='stop')
        return ToolGenerationResponse(message=ToolMessage(role='assistant', tool_calls=[ToolCall(id='model-id', name='write', arguments={'value':42})]), model_name=self.name, finish_reason='tool_calls')

@pytest.mark.asyncio
@pytest.mark.parametrize('scenario', ['success','failure','denied','quality','unknown'])
async def test_application_durable_agent_tool_path(tmp_path, scenario):
    backend = Backend()
    backend.fail = scenario == 'unknown'
    local = ToolProvider('local', scenario == 'failure')
    cloud = ToolProvider('cloud')
    storage = Storage()
    def binding(provider, location, quality):
        return ModelBinding(ModelProfile(ModelCandidate(provider.name, frozenset({'text','tools'}), quality, ModelPricing(Decimal(0),Decimal(0))), location, ContextBudget(4096,512,256)), provider)
    def tools(principal, session, workflow):
        assert principal == 'alice'
        gateway = DurableToolGateway(backend, ToolPermissionPolicy({'write':ToolPermission.AUTO}), {'write':ToolRule(frozenset({'general'}), lambda a: a == {'value':42}, lambda a:'resource')}, lambda event:None, IdempotencyExecutor(OperationStore(tmp_path/'operations.db')), session_id=session, workflow_id=workflow)
        return gateway, frozenset() if scenario == 'denied' else frozenset({'resource'}), [{'name':'write','input_schema':{'type':'object'}}]
    def app():
        return build_application([binding(local,ModelLocation.LOCAL,.5),binding(cloud,ModelLocation.CLOUD,.9)], {'s':ScopedSession('alice',storage)}, workflow_store=SQLiteStore(tmp_path/'workflow.db'), durable_tools=tools)
    request = ApplicationRequest('Write value','s',ExecutionMode.AGENT,'job')
    ctx = context(quality=.8 if scenario == 'quality' else 0)
    if scenario == 'success':
        assert (await app().execute(request,ctx)).content == '42'
    else:
        with pytest.raises(ProviderError):
            await app().execute(request,ctx)
    count = len(local.calls)
    with pytest.raises(ProviderError):
        await app().execute(request,ctx)
    assert len(local.calls) == count
    assert backend.calls == (1 if scenario in ('success','failure','unknown') else 0)
    assert not cloud.calls and not storage.messages
