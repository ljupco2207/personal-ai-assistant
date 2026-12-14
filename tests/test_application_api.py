from decimal import Decimal
import pytest
from fastapi.testclient import TestClient
from test_api_sessions import V, auth, create, Storage
from personal_ai_assistant.api.app import create_app
from personal_ai_assistant.api.application_api import ApplicationAPI
from personal_ai_assistant.api.session_manager import SessionManager
from personal_ai_assistant.application import build_application
from personal_ai_assistant.capstone.service import AssistantService
from personal_ai_assistant.capstone.models import AssistantResponse, Message, Role
from personal_ai_assistant.capstone.exceptions import ProviderError
from personal_ai_assistant.routing import ModelBinding, ModelProfile, ModelLocation
from personal_ai_assistant.multi_agent.optimization import ModelCandidate, ModelPricing
from personal_ai_assistant.memory.context_budget import ContextBudget

class Provider:
    def __init__(self): self.calls = []; self.fail = False
    async def generate(self, messages):
        self.calls.append(messages)
        return AssistantResponse(Message(Role.ASSISTANT, 'answer'), 'local')
    async def stream(self, messages):
        self.calls.append(messages)
        yield 'one'
        if self.fail: raise ProviderError('secret internal detail')
        yield ' two'

@pytest.fixture
def setup():
    provider = Provider()
    binding = ModelBinding(ModelProfile(ModelCandidate('local', frozenset({'text','streaming'}), .5,
        ModelPricing(Decimal(0), Decimal(0))), ModelLocation.LOCAL, ContextBudget(4096,512,256)), provider)
    application = build_application([binding], {})
    manager = SessionManager(lambda: AssistantService(provider, Storage()))
    with TestClient(create_app(verifier=V, session_manager=manager, application_api=ApplicationAPI(application))) as client:
        sid = create(client)
        yield client, sid, provider, manager, application

def test_execute(setup):
    c,s,p,m,a = setup
    r = c.post('/application/execute', headers=auth(), json={'session_id':s,'message':'hello'})
    assert r.status_code == 200 and r.json()['content'] == 'answer'
    assert r.json()['request_id'] == r.headers['x-request-id']
    assert len(m.get('a',s).service.storage.messages) == 2
    assert not a.contexts._sessions

@pytest.mark.parametrize('path', ['/application/execute','/application/stream'])
def test_owner_and_spoof(setup,path):
    c,s,p,m,a = setup
    body = {'session_id':s,'message':'hello'}
    assert c.post(path,json=body).status_code == 401
    assert c.post(path,headers=auth('b'),json=body).status_code == 404
    assert c.post(path,headers=auth(),json={**body,'principal_id':'admin'}).status_code == 422
    assert not p.calls

@pytest.mark.parametrize('fail',[False,True])
def test_stream(setup,fail):
    c,s,p,m,a = setup
    p.fail = fail
    r = c.post('/application/stream',headers=auth(),json={'session_id':s,'message':'hello'})
    assert r.status_code == 200 and 'event: delta' in r.text
    assert ('event: error' in r.text) == fail
    assert ('event: done' in r.text) != fail
    assert 'secret internal detail' not in r.text
    assert len(m.get('a',s).service.storage.messages) == (0 if fail else 2)
    assert not m.get('a',s).busy and not a.contexts._sessions

def test_unsupported_stream(setup):
    c,s,p,m,a = setup
    assert c.post('/application/stream',headers=auth(),json={'session_id':s,'message':'hello','mode':'agent'}).status_code == 422
    assert not p.calls

def test_knowledge_without_documents(setup):
    c,s,p,m,a = setup
    r = c.post('/application/execute',headers=auth(),json={'session_id':s,'message':'hello','mode':'knowledge'})
    assert r.status_code == 200 and not r.json()['sources'] and not p.calls
