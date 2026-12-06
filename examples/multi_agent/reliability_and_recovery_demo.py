"""Reliability and recovery: offline demonstration."""
import asyncio
from personal_ai_assistant.multi_agent import RetryExecutor, RetryPolicy, SQLiteStore, WorkflowPlan, WorkflowTask, ResilientWorkflowExecutor
from tempfile import TemporaryDirectory
from pathlib import Path

async def main():
    attempts = 0
    async def read():
        nonlocal attempts
        attempts += 1
        if attempts == 1: raise ConnectionError('simulated outage')
        return 'available'
    value = await RetryExecutor(RetryPolicy(base_delay=0)).execute(read,safe_to_retry=True)
    assert attempts == 2
    print('Recovered:', value, 'Attempts:', attempts)
    with TemporaryDirectory() as directory:
        store = SQLiteStore(Path(directory)/'demo.db')
        plan = WorkflowPlan((WorkflowTask('read','read'),))
        async def execute(task, context): return value
        for _ in range(2):
            result = await ResilientWorkflowExecutor(store).run(plan,scope='demo',workflow_id='read',execute=execute,authorized=lambda task: True)
            print('Checkpoint status:', result.status)

if __name__ == "__main__":
    asyncio.run(main())
