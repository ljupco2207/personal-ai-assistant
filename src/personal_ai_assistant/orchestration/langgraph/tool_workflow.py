from typing import TypedDict, Any
from langgraph.graph import StateGraph, START, END
from ..tool_executor import SharedToolExecutor
from ..workflow_router import ToolRequest

class ToolState(TypedDict, total=False):
    name: str
    arguments: dict[str, Any]
    result: Any

class LangGraphAdapter:
    def __init__(self, executor: SharedToolExecutor):
        async def execute(state: ToolState):
            return {'result': await executor.execute(state['name'], state['arguments'])}
        builder = StateGraph(ToolState)
        builder.add_node('execute', execute)
        builder.add_edge(START, 'execute')
        builder.add_edge('execute', END)
        self._graph = builder.compile()

    async def run(self, request: ToolRequest):
        return (await self._graph.ainvoke({'name': request.name, 'arguments': request.arguments}))['result']
