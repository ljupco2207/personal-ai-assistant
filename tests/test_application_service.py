import asyncio
from decimal import Decimal
import pytest
from personal_ai_assistant.application import (build_application, ScopedSession, ApplicationRequest, ExecutionContext, ExecutionMode)
from personal_ai_assistant.capstone.models import AssistantResponse, Message, Role
from personal_ai_assistant.capstone.exceptions import ProviderError
from personal_ai_assistant.routing import ModelBinding, ModelProfile, ModelLocation, RoutingRequirements, PrivacyLevel
from personal_ai_assistant.multi_agent.optimization import ModelCandidate, ModelPricing
from personal_ai_assistant.memory.context_budget import ContextBudget
from personal_ai_assistant.rag.document import DocumentChunk
from personal_ai_assistant.rag.vector_store import SearchResult

class Storage:
    def __init__(self): self.messages = []
    async def load(self): return list(self.messages)
    async def save(self, messages): self.messages = list(messages)

class Provider:
    def __init__(self, name, answer='answer'): self.name, self.answer, self.calls = name, answer, []
    async def generate(self, messages):
        self.calls.append(messages)
        return AssistantResponse(Message(Role.ASSISTANT,self.answer),self.name)

class Retriever:
    def retrieve(self, query, k=5):
        return [SearchResult(DocumentChunk('c','d','private.txt','private evidence',0,2),1.0)]

def binding(provider, location, quality):
    return ModelBinding(ModelProfile(ModelCandidate(provider.name,frozenset({'text'}),quality,ModelPricing(Decimal(0),Decimal(0))),location,ContextBudget(4096,512,256)),provider)

def context(principal='alice', quality=0):
    return ExecutionContext('request',principal,asyncio.get_running_loop().time()+10,RoutingRequirements(PrivacyLevel.PUBLIC,frozenset({'cloud'}),quality))

@pytest.fixture
def setup():
    local, cloud, storage = Provider('local','answer [Source 1]'), Provider('cloud'), Storage()
    app = build_application([binding(local,ModelLocation.LOCAL,.5),binding(cloud,ModelLocation.CLOUD,.9)],{'s':ScopedSession('alice',storage,Retriever()),'empty':ScopedSession('alice',Storage())})
    return app,local,cloud,storage

@pytest.mark.asyncio
async def test_public_chat(setup):
    app,local,cloud,storage = setup
    result = await app.execute(ApplicationRequest('hello','s'),context(quality=.8))
    assert result.model_names == ('cloud',) and len(storage.messages)==2 and not local.calls

@pytest.mark.asyncio
async def test_history_restricts_cloud(setup):
    app,local,cloud,storage = setup
    storage.messages = [Message(Role.USER,'private history')]
    await app.execute(ApplicationRequest('hello','s'),context())
    assert local.calls and not cloud.calls

@pytest.mark.asyncio
async def test_private_documents(setup):
    app,local,cloud,storage = setup
    result = await app.execute(ApplicationRequest('question','s',ExecutionMode.KNOWLEDGE),context())
    assert result.sources[0].document_id=='d' and not cloud.calls
    assert 'private evidence' in local.calls[0][-1].content

@pytest.mark.asyncio
async def test_no_documents(setup):
    app,local,cloud,_ = setup
    result = await app.execute(ApplicationRequest('question','empty',ExecutionMode.KNOWLEDGE),context())
    assert 'enough information' in result.content and not local.calls and not cloud.calls

@pytest.mark.asyncio
async def test_cross_user_denied(setup):
    app,local,cloud,storage = setup
    with pytest.raises(PermissionError): await app.execute(ApplicationRequest('hello','s'),context('bob'))
    assert not local.calls and not cloud.calls and not storage.messages

@pytest.mark.asyncio
async def test_invalid_citation_not_saved(setup):
    app,local,cloud,storage = setup
    local.answer = 'answer [Source 99]'
    with pytest.raises(ProviderError): await app.execute(ApplicationRequest('question','s',ExecutionMode.KNOWLEDGE),context())
    assert not storage.messages and not cloud.calls

@pytest.mark.asyncio
async def test_agent(setup):
    app,local,cloud,storage = setup
    result = await app.execute(ApplicationRequest('Explain Python','s',ExecutionMode.AGENT),context())
    assert result.content == local.answer or result.content == cloud.answer
    assert len(storage.messages)==2

@pytest.mark.asyncio
async def test_expired_deadline(setup):
    app,local,cloud,storage = setup
    with pytest.raises(TimeoutError): await app.execute(ApplicationRequest('hello','s'),ExecutionContext('r','alice',0))
    assert not local.calls and not cloud.calls

@pytest.mark.asyncio
async def test_private_quality_conflict(setup):
    app,local,cloud,storage = setup
    with pytest.raises(ProviderError):
        await app.execute(ApplicationRequest('question','s',ExecutionMode.KNOWLEDGE),context(quality=.8))
    assert not local.calls and not cloud.calls and not storage.messages

@pytest.mark.asyncio
async def test_memory_restricts_cloud(setup):
    app,local,cloud,storage = setup
    async def memory(session, query): return 'private memory'
    app.contexts.memory = memory
    await app.execute(ApplicationRequest('hello','s'),context())
    assert not cloud.calls and 'private memory' in local.calls[0][1].content
