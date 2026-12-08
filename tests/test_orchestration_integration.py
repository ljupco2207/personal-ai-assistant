import asyncio
import json
import pytest
from personal_ai_assistant.capstone.tool_permissions import ToolPermission, ToolPermissionPolicy
from personal_ai_assistant.orchestration.tool_executor import SharedToolExecutor
from personal_ai_assistant.orchestration.workflow_router import ToolRequest
from personal_ai_assistant.orchestration.supervisor_adapter import SupervisorAdapter
from personal_ai_assistant.orchestration.langgraph.tool_workflow import LangGraphAdapter

class Backend:
    async def execute(self, name, arguments): return {'result': arguments['a'] + arguments['b']}

def test_both_engines():
    async def run():
        executor = SharedToolExecutor(ToolPermissionPolicy({'add': ToolPermission.AUTO}))
        executor.register('add', Backend())
        request = ToolRequest('add', {'a': 2, 'b': 3})
        result = await SupervisorAdapter(executor).run(request)
        assert result.is_success
        assert json.loads(result.output) == {'result': 5}
        assert await LangGraphAdapter(executor).run(request) == {'result': 5}
    asyncio.run(run())

def test_both_engines_deny():
    async def run():
        executor = SharedToolExecutor(ToolPermissionPolicy({}))
        request = ToolRequest('add', {})
        assert not (await SupervisorAdapter(executor).run(request)).is_success
        with pytest.raises(PermissionError): await LangGraphAdapter(executor).run(request)
    asyncio.run(run())
