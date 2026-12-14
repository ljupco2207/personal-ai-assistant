"""Demonstrate authorized replay using a local simulated backend."""
import asyncio
from tempfile import TemporaryDirectory
from pathlib import Path
from personal_ai_assistant.application.durable_execution import DurableToolGateway
from personal_ai_assistant.capstone.idempotency_executor import IdempotencyExecutor
from personal_ai_assistant.capstone.operation_store import OperationStore
from personal_ai_assistant.capstone.tool_permissions import ToolPermission, ToolPermissionPolicy
from personal_ai_assistant.security.security_gateway import SecurityContext, ToolRule, SecurityDenied

class Backend:
    calls = 0
    async def execute(self, name, arguments):
        self.calls += 1
        return arguments['value']

async def main():
    with TemporaryDirectory() as directory:
        backend = Backend()
        gateway = DurableToolGateway(backend, ToolPermissionPolicy({'write': ToolPermission.AUTO}),
            {'write': ToolRule(frozenset({'general'}), lambda a: isinstance(a.get('value'), int), lambda a: 'demo')},
            lambda event: print('Audit:', event), IdempotencyExecutor(OperationStore(Path(directory)/'operations.db')),
            session_id='demo', workflow_id='job')
        context = SecurityContext('alice', 'general', frozenset({'demo'}))
        for _ in range(2):
            print('Result:', await gateway.execute_operation(context, 'operation', 'write', {'value': 42}))
        try:
            await gateway.execute_operation(SecurityContext('alice','general',frozenset()), 'operation', 'write', {'value':42})
        except SecurityDenied:
            print('Replay denied after resource revocation')
        assert backend.calls == 1
        print('Backend calls:', backend.calls)

if __name__ == '__main__':
    asyncio.run(main())
