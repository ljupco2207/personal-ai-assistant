"""Supervisor routing: offline demonstration."""
import asyncio
from personal_ai_assistant.multi_agent import Supervisor, AgentRequest
from mock_agents import delegator, ELIGIBLE

async def main():
    result = await Supervisor(delegator()).run((AgentRequest('explain RAG'), AgentRequest('implement API')), eligible_names=ELIGIBLE)
    assert result.is_success
    print('Delegations:', result.delegation_count)
    for item in result.results: print(item.agent_name, item.output)

if __name__ == "__main__":
    asyncio.run(main())
