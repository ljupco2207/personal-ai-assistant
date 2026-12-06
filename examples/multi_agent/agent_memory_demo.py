"""Agent memory: offline demonstration."""
import asyncio
from personal_ai_assistant.multi_agent import InMemoryAgentMemoryStore, AgentMemoryManager, AgentMemoryPolicy, MemoryScope

async def main():
    store = InMemoryAgentMemoryStore()
    research = AgentMemoryManager(store, AgentMemoryPolicy('demo-user','demo-workflow','research',True,True))
    coding = AgentMemoryManager(store, AgentMemoryPolicy('demo-user','demo-workflow','coding',True,True))
    await research.write(scope=MemoryScope.PRIVATE,key='notes',content='draft')
    await research.write(scope=MemoryScope.WORKFLOW,key='api',content='GET /items')
    assert await coding.read(scope=MemoryScope.PRIVATE,key='notes') is None
    print('Shared:', (await coding.read(scope=MemoryScope.WORKFLOW,key='api')).content)
    print('Private notes hidden')
    await store.clear_workflow('demo-user','demo-workflow')

if __name__ == "__main__":
    asyncio.run(main())
