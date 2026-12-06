"""Adaptive planning: offline demonstration."""
import asyncio
from personal_ai_assistant.multi_agent import ReflectionDecision
from mock_planning import run

async def main():
    result = await run()
    assert result.decision == ReflectionDecision.COMPLETE
    print('Decision:', result.decision, 'Attempts:', result.attempted_tasks)

if __name__ == "__main__":
    asyncio.run(main())
