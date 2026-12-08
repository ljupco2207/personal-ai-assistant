import asyncio
import pytest
from personal_ai_assistant.capstone.tool_permissions import ToolPermission, ToolPermissionPolicy
from personal_ai_assistant.orchestration.tool_executor import SharedToolExecutor
from personal_ai_assistant.orchestration.workflow_router import WorkflowRouter, ToolRequest

class Backend:
    def __init__(self): self.calls = 0
    async def execute(self, name, arguments):
        self.calls += 1
        return arguments

def test_allowed():
    backend = Backend()
    executor = SharedToolExecutor(ToolPermissionPolicy({'x': ToolPermission.AUTO}))
    executor.register('x', backend)
    assert asyncio.run(executor.execute('x', {'a': 1})) == {'a': 1}
    assert backend.calls == 1

@pytest.mark.parametrize('permission', [ToolPermission.DENY, ToolPermission.APPROVAL])
def test_denied(permission):
    backend = Backend()
    executor = SharedToolExecutor(ToolPermissionPolicy({'x': permission}))
    executor.register('x', backend)
    with pytest.raises(PermissionError): asyncio.run(executor.execute('x', {}))
    assert backend.calls == 0

def test_unknown():
    executor = SharedToolExecutor(ToolPermissionPolicy({}))
    with pytest.raises(PermissionError): asyncio.run(executor.execute('x', {}))

def test_duplicate():
    executor = SharedToolExecutor(ToolPermissionPolicy({}))
    executor.register('x', Backend())
    with pytest.raises(ValueError): executor.register('x', Backend())

def test_timeout():
    class Slow:
        async def execute(self, name, arguments): await asyncio.sleep(1)
    executor = SharedToolExecutor(ToolPermissionPolicy({'x': ToolPermission.AUTO}), .01)
    executor.register('x', Slow())
    with pytest.raises(TimeoutError): asyncio.run(executor.execute('x', {}))

def test_router():
    class Engine:
        async def run(self, request): return request.name
    router = WorkflowRouter({'test': Engine()})
    assert asyncio.run(router.run('test', ToolRequest('x', {}))) == 'x'
    with pytest.raises(KeyError): asyncio.run(router.run('missing', ToolRequest('x', {})))
