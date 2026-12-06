"""Basic multi agent: offline demonstration."""
import asyncio
from personal_ai_assistant.multi_agent import AgentRequest

async def main():
    from mock_agents import registry
    agents = registry()
    for agent in agents.list_agents():
        result = await agent.run(AgentRequest('Demonstrate specialization'))
        assert result.is_success
        print(result.agent_name, result.output)

if __name__ == "__main__":
    asyncio.run(main())
