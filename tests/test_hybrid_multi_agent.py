import pytest
from types import SimpleNamespace
from personal_ai_assistant.multi_agent.agent_request import AgentRequest
from personal_ai_assistant.multi_agent.agent_model_policy import AgentModelPolicy
from personal_ai_assistant.routing.routing_request import PrivacyLevel, RoutingRequirements
from personal_ai_assistant.multi_agent.hybrid_execution_engine import HybridExecutionEngine
from personal_ai_assistant.capstone.tool_call_models import ToolMessage, ToolCall, ToolGenerationResponse
from personal_ai_assistant.capstone.exceptions import ProviderError
from personal_ai_assistant.security.security_gateway import SecurityGateway, SecurityContext, ToolRule
from personal_ai_assistant.capstone.tool_permissions import ToolPermissionPolicy, ToolPermission

@pytest.mark.parametrize('privacy,expected', [(None,PrivacyLevel.UNKNOWN),('private',PrivacyLevel.PRIVATE),('internal',PrivacyLevel.INTERNAL),('public',PrivacyLevel.PUBLIC)])
def test_policy(privacy,expected):
    policy = AgentModelPolicy(RoutingRequirements(PrivacyLevel.PUBLIC,frozenset({'cloud'})))
    assert policy.for_request(AgentRequest('task',privacy=privacy)).privacy is expected

def test_policy_cannot_downgrade():
    assert AgentModelPolicy().for_request(AgentRequest('task',privacy='public')).privacy is PrivacyLevel.UNKNOWN

def test_invalid_privacy():
    with pytest.raises(ValueError): AgentRequest('task',privacy='invalid')

@pytest.mark.asyncio
@pytest.mark.parametrize('fail', [False,True])
async def test_pinned_tool_loop(fail):
    executed = []
    class Backend:
        async def execute(self,name,args):
            executed.append(args)
            return 6
    class Provider:
        async def generate_with_tools(self,history,tools):
            if history[-1].role == 'tool':
                if fail: raise ProviderError('failed')
                return ToolGenerationResponse(message=ToolMessage(role='assistant',content='6'),model_name='local',finish_reason='stop')
            return ToolGenerationResponse(message=ToolMessage(role='assistant',tool_calls=[ToolCall(id='one',name='multiply',arguments={'a':2,'b':3})]),model_name='local',finish_reason='tool_calls')
    binding = SimpleNamespace(provider=Provider(),profile=SimpleNamespace(candidate=SimpleNamespace(name='local')))
    class Router:
        def rank(self,*args,**kwargs): return [binding]
    gateway = SecurityGateway(Backend(),ToolPermissionPolicy({'multiply':ToolPermission.AUTO}),{'multiply':ToolRule(frozenset({'coding'}),lambda a: a=={'a':2,'b':3},lambda a:'math')},lambda e:None)
    config = SimpleNamespace(name='coding',system_prompt='math',timeout_seconds=5,max_steps=3)
    engine = HybridExecutionEngine(Router(),AgentModelPolicy(),config,gateway=gateway,security_context=SecurityContext('user','coding',frozenset({'math'})),local_tools=[{'name':'multiply','input_schema':{'type':'object'}}])
    if fail:
        with pytest.raises(ProviderError): await engine.run_request(AgentRequest('multiply'))
    else:
        assert await engine.run_request(AgentRequest('multiply')) == '6'
    assert executed == [{'a':2,'b':3}]
