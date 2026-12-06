import asyncio
import json
import pytest
from personal_ai_assistant.multi_agent import (
    MemoryScope, AgentMemoryPolicy, AgentMemoryManager, InMemoryAgentMemoryStore,
    MemoryVersionConflictError, MemoryCapacityError, AgentMemoryContextBuilder, AgentRequest,
)

P = MemoryScope.PRIVATE
W = MemoryScope.WORKFLOW

def manager(store, name='research', user='u', workflow='w', read=True, write=True):
    return AgentMemoryManager(store, AgentMemoryPolicy(user, workflow, name, read, write))

@pytest.mark.asyncio
async def test_private():
    s = InMemoryAgentMemoryStore()
    a, b = manager(s), manager(s, 'coding')
    await a.write(scope=P, key='notes', content='private')
    assert await b.read(scope=P, key='notes') is None
    assert not await b.records()

@pytest.mark.asyncio
async def test_shared():
    s = InMemoryAgentMemoryStore()
    a, b = manager(s), manager(s, 'coding')
    await a.write(scope=W, key='api', content='GET')
    r = await b.read(scope=W, key='api')
    assert r.content == 'GET'
    r = await b.write(scope=W, key='api', content='POST', expected_version=1)
    assert (r.version, r.owner, r.updated_by) == (2, 'research', 'coding')

@pytest.mark.asyncio
@pytest.mark.parametrize('user,workflow', [('other','w'), ('u','other')])
async def test_isolation(user, workflow):
    s = InMemoryAgentMemoryStore()
    await manager(s).write(scope=W, key='api', content='secret')
    b = manager(s, user=user, workflow=workflow)
    assert await b.read(scope=W, key='api') is None
    assert not await b.records()

@pytest.mark.asyncio
async def test_permissions():
    s = InMemoryAgentMemoryStore()
    a = manager(s, read=False, write=False)
    with pytest.raises(PermissionError): await a.read(scope=W, key='api')
    with pytest.raises(PermissionError): await a.write(scope=W, key='api', content='x')
    with pytest.raises(PermissionError): await a.write(scope='persistent', key='api', content='x')

@pytest.mark.asyncio
async def test_conflict():
    s = InMemoryAgentMemoryStore()
    a, b = manager(s), manager(s, 'coding')
    await a.write(scope=W, key='api', content='initial')
    results = await asyncio.gather(*(m.write(scope=W, key='api', content=m._policy.agent_name, expected_version=1) for m in (a,b)), return_exceptions=True)
    assert sum(isinstance(r, MemoryVersionConflictError) for r in results) == 1
    assert (await a.read(scope=W, key='api')).version == 2

@pytest.mark.asyncio
async def test_capacity():
    a = manager(InMemoryAgentMemoryStore(capacity=1, max_content_characters=4))
    await a.write(scope=P, key='a', content='1234')
    with pytest.raises(MemoryCapacityError): await a.write(scope=P, key='b', content='x')
    with pytest.raises(MemoryCapacityError): await a.write(scope=P, key='a', content='12345', expected_version=1)

@pytest.mark.asyncio
async def test_context():
    s = InMemoryAgentMemoryStore()
    a, b = manager(s), manager(s, 'coding')
    await a.write(scope=P, key='notes', content='private')
    await a.write(scope=W, key='api', content='approved')
    request = AgentRequest('code', 'original')
    enriched = await AgentMemoryContextBuilder().enrich(request, b)
    data = json.loads(enriched.context)
    assert enriched.request_id == request.request_id
    assert data['reference_context'] == 'original'
    assert [r['key'] for r in data['agent_memory']] == ['api']

@pytest.mark.asyncio
async def test_context_limit():
    a = manager(InMemoryAgentMemoryStore())
    await a.write(scope=P, key='large', content='x'*1000)
    r = await AgentMemoryContextBuilder(200).enrich(AgentRequest('task'), a)
    assert not json.loads(r.context)['agent_memory']
    with pytest.raises(ValueError): await AgentMemoryContextBuilder(1).enrich(AgentRequest('task'), a)

@pytest.mark.asyncio
async def test_cleanup():
    s = InMemoryAgentMemoryStore()
    a, b = manager(s), manager(s, workflow='other')
    for m in (a,b): await m.write(scope=P, key='a', content='x')
    await s.clear_workflow('u','w')
    assert not await a.records()
    assert len(await b.records()) == 1
