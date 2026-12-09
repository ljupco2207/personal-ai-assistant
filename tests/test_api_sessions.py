import time
import jwt
import pytest
from fastapi.testclient import TestClient
from personal_ai_assistant.api.authentication import JWTVerifier
from personal_ai_assistant.api.app import create_app
from personal_ai_assistant.api.session_manager import SessionManager
from personal_ai_assistant.capstone.service import AssistantService
from personal_ai_assistant.capstone.models import AssistantResponse, Message, Role

V = JWTVerifier('a'*32, 'issuer', 'api')

class Storage:
    def __init__(self): self.messages = []
    async def load(self): return self.messages.copy()
    async def save(self, messages): self.messages = messages.copy()

class Provider:
    async def generate(self, messages):
        return AssistantResponse(Message(Role.ASSISTANT, str(len(messages))), 'test')
    async def stream(self, messages): yield str(len(messages))

def factory(): return AssistantService(Provider(), Storage())

def auth(subject='a', key=V.secret, **claims):
    now = int(time.time())
    payload = dict(sub=subject, iss=V.issuer, aud=V.audience, iat=now, exp=now+60)
    payload.update(claims)
    return {'Authorization': 'Bearer '+jwt.encode(payload, key, algorithm='HS256')}

@pytest.fixture
def client():
    with TestClient(create_app(factory, verifier=V)) as c: yield c

def create(c, owner='a'):
    r = c.post('/sessions', headers=auth(owner))
    assert r.status_code == 201
    return r.json()['session_id']

@pytest.mark.parametrize('headers', [{}, {'Authorization':'Bearer garbage'}, auth(key='b'*32), auth(exp=1), auth(iss='wrong'), auth(aud='wrong'), auth(subject=''), auth(iat=int(time.time())+1000)])
def test_invalid(client, headers):
    assert client.post('/sessions', headers=headers).status_code == 401

@pytest.mark.parametrize('method,path', [('GET','/sessions'),('GET','/sessions/x'),('DELETE','/sessions/x'),('POST','/chat'),('POST','/chat/stream')])
def test_protected(client, method, path):
    assert client.request(method,path,json={'session_id':'x','message':'hi'}).status_code == 401

def test_unconfigured():
    with TestClient(create_app(factory)) as c:
        assert c.post('/sessions',headers=auth()).status_code == 503

def test_ownership(client):
    a,b=create(client),create(client,'b')
    assert client.get('/sessions',headers=auth()).json()==[{'session_id':a}]
    assert client.get('/sessions/'+a,headers=auth()).status_code==200
    assert client.get('/sessions/'+b,headers=auth()).status_code==404
    assert client.delete('/sessions/'+b,headers=auth()).status_code==404
    for path in ['/chat','/chat/stream']:
        assert client.post(path,headers=auth(),json={'session_id':b,'message':'hi'}).status_code==404
    assert client.delete('/sessions/'+a,headers=auth()).status_code==204
    assert client.get('/sessions/'+a,headers=auth()).status_code==404

def test_history(client):
    a,b=create(client),create(client)
    def chat(s): return client.post('/chat',headers=auth(),json={'session_id':s,'message':'hi'}).json()['answer']
    assert chat(a)=='1'
    assert chat(a)=='3'
    assert chat(b)=='1'
    r=client.post('/chat/stream',headers=auth(),json={'session_id':a,'message':'hi'})
    assert '"text": "5"' in r.text
    assert chat(a)=='7'

def test_spoof(client):
    a=create(client)
    assert client.post('/chat',headers=auth(),json={'session_id':a,'message':'hi','user_id':'b'}).status_code==422

def test_busy():
    m=SessionManager(factory)
    a=m.create('a'); b=m.create('b')
    assert m.acquire('a',a.id) is a
    with pytest.raises(RuntimeError): m.acquire('a',a.id)
    with pytest.raises(RuntimeError): m.delete('a',a.id)
    assert m.acquire('b',b.id) is b
    a.busy=False
    m.delete('a',a.id)

def test_weak_secret():
    with pytest.raises(ValueError): JWTVerifier('short','issuer','api')
