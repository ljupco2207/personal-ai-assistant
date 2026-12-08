import asyncio
from personal_ai_assistant.capstone.tool_permissions import ToolPermission, ToolPermissionPolicy
from personal_ai_assistant.integrations.mcp.client import connect
from personal_ai_assistant.integrations.mcp.server_config import ServerConfig
from personal_ai_assistant.integrations.mcp.tool_adapter import ToolAdapter
from personal_ai_assistant.orchestration.tool_executor import SharedToolExecutor
from personal_ai_assistant.orchestration.workflow_router import WorkflowRouter, ToolRequest
from personal_ai_assistant.orchestration.supervisor_adapter import SupervisorAdapter
from personal_ai_assistant.orchestration.langgraph.tool_workflow import LangGraphAdapter

async def main():
    name = 'local.add_numbers'
    async with connect(ServerConfig()) as session:
        adapter = ToolAdapter('local', session, {name})
        await adapter.discover()
        executor = SharedToolExecutor(ToolPermissionPolicy({name: ToolPermission.AUTO}))
        executor.register(name, adapter)
        router = WorkflowRouter({'supervisor': SupervisorAdapter(executor), 'langgraph': LangGraphAdapter(executor)})
        request = ToolRequest(name, {'a': 10, 'b': 20})
        result = await router.run('supervisor', request)
        assert result.is_success, result.error_code
        print('Supervisor:', result.output)
        result = await router.run('langgraph', request)
        assert result.structured_content == {'result': 30}
        print('LangGraph:', result)

if __name__ == '__main__':
    asyncio.run(main())
