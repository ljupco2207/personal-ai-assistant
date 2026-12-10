import asyncio
from decimal import Decimal
import pytest
from pydantic import BaseModel
from personal_ai_assistant.routing import *
from personal_ai_assistant.memory.context_budget import ContextBudget
from personal_ai_assistant.multi_agent.optimization import ModelCandidate, ModelPricing
from personal_ai_assistant.capstone.models import Message, Role, AssistantResponse
from personal_ai_assistant.capstone.exceptions import ProviderError, ProviderConnectionError, ProviderAuthenticationError

class Fake:
    def __init__(self, name):
        self.name = name
        self.calls = 0
        self.error = None
        self.partial = False
    async def generate(self, messages):
        self.calls += 1
        if self.error: raise self.error
        return AssistantResponse(Message(Role.ASSISTANT, self.name), self.name)
    async def stream(self, messages):
        self.calls += 1
        if self.partial: yield 'partial '
        if self.error: raise self.error
        yield self.name
    async def generate_structured(self, messages, response_model):
        self.calls += 1
        return response_model(value=self.name)

class Result(BaseModel):
    value: str

def setup():
    local, cloud = Fake('local'), Fake('cloud')
    def bind(p, location, quality, price, context):
        return ModelBinding(ModelProfile(ModelCandidate(p.name, frozenset({'text','streaming','structured'}), quality, ModelPricing(Decimal(price),Decimal(price))), location, ContextBudget(context,512,256)),p)
    registry = ModelRegistry([bind(local,ModelLocation.LOCAL,.5,0,4096),bind(cloud,ModelLocation.CLOUD,.9,3,32000)])
    return local,cloud,HybridModelRouter(registry)

MSG = [Message(Role.USER,'Explain RAG')]
PUBLIC = RoutingRequirements(PrivacyLevel.PUBLIC,frozenset({'cloud'}))

@pytest.mark.parametrize('privacy,allowed,expected', [(PrivacyLevel.UNKNOWN,True,'local'),(PrivacyLevel.PRIVATE,True,'local'),(PrivacyLevel.PUBLIC,False,'local'),(PrivacyLevel.INTERNAL,True,'cloud'),(PrivacyLevel.PUBLIC,True,'cloud')])
def test_authorization(privacy,allowed,expected):
    l,c,r=setup()
    req=RoutingRequirements(privacy,frozenset({'cloud'}) if allowed else frozenset())
    names=[b.profile.candidate.name for b in r.rank(MSG,req,'text')]
    assert ('cloud' in names)==(expected=='cloud')

@pytest.mark.asyncio
@pytest.mark.parametrize('req,expected', [(RoutingRequirements(),'local'),(PUBLIC,'local'),(RoutingRequirements(PrivacyLevel.PUBLIC,frozenset({'cloud'}),.8),'cloud')])
async def test_selection(req,expected):
    l,c,r=setup()
    assert (await HybridProvider(r,req).generate(MSG)).model_name==expected

@pytest.mark.asyncio
@pytest.mark.parametrize('req,allowed',[(PUBLIC,True),(RoutingRequirements(),False),(RoutingRequirements(PrivacyLevel.PRIVATE,frozenset({'cloud'})),False)])
async def test_fallback(req,allowed):
    l,c,r=setup(); l.error=ProviderConnectionError('failure'); p=HybridProvider(r,req)
    if allowed: assert (await p.generate(MSG)).model_name=='cloud'
    else:
        with pytest.raises(ProviderError): await p.generate(MSG)
    assert c.calls==int(allowed)

@pytest.mark.asyncio
async def test_auth_failure():
    l,c,r=setup(); l.error=ProviderAuthenticationError('failure')
    with pytest.raises(ProviderAuthenticationError): await HybridProvider(r,PUBLIC).generate(MSG)
    assert c.calls==0

@pytest.mark.asyncio
@pytest.mark.parametrize('partial,allowed',[(False,True),(True,True),(False,False)])
async def test_stream(partial,allowed):
    l,c,r=setup(); l.error=ProviderConnectionError('failure'); l.partial=partial
    p=HybridProvider(r,PUBLIC if allowed else RoutingRequirements()); chunks=[]
    if allowed and not partial:
        assert [s async for s in p.stream(MSG)]==['cloud']
    else:
        with pytest.raises(ProviderError):
            async for s in p.stream(MSG): chunks.append(s)
        assert c.calls==0
        assert chunks==(['partial '] if partial else [])

@pytest.mark.asyncio
async def test_structured():
    l,c,r=setup(); assert (await HybridProvider(r).generate_structured(MSG,Result)).value=='local'

@pytest.mark.asyncio
async def test_context():
    l,c,r=setup(); messages=[Message(Role.SYSTEM,'x'*15000),*MSG]
    with pytest.raises(NoEligibleModelError): await HybridProvider(r).generate(messages)
    assert (await HybridProvider(r,PUBLIC).generate(messages)).model_name=='cloud'
    assert l.calls==0

@pytest.mark.asyncio
async def test_concurrent_privacy():
    l,c,r=setup(); l.error=ProviderConnectionError('failure')
    a,b=await asyncio.gather(HybridProvider(r).generate(MSG),HybridProvider(r,PUBLIC).generate(MSG),return_exceptions=True)
    assert isinstance(a,ProviderError) and b.model_name=='cloud' and c.calls==1

def test_duplicate():
    l,c,r=setup()
    with pytest.raises(ValueError): ModelRegistry([r.registry.bindings[0]]*2)

def test_capability():
    l,c,r=setup()
    with pytest.raises(NoEligibleModelError): r.rank(MSG,RoutingRequirements(capabilities=frozenset({'vision'})),'text')
