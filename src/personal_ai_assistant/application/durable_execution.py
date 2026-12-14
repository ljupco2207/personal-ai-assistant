"""Opt-in durable agent tasks and authorized local tool operations.

Interrupted tasks remain blocked; no automatic replay of ambiguous effects.
"""
import hashlib
import json

from ..capstone.exceptions import ProviderError
from ..multi_agent.resilient_workflow import ResilientWorkflowExecutor
from ..multi_agent.workflow_plan import WorkflowPlan
from ..multi_agent.workflow_task import WorkflowTask
from ..security.security_gateway import SecurityGateway


def scope_key(*parts):
    return hashlib.sha256(json.dumps(parts, separators=(',', ':')).encode()).hexdigest()


class DurableAgentRunner:
    def __init__(self, store, runner, *, tool_runner=None):
        self.executor = ResilientWorkflowExecutor(store)
        self.runner = runner
        self.tool_runner = tool_runner

    async def run(self, request, context, reference, requirements):
        # Bind the exact context and routing authorization to the persisted plan.
        policy = [requirements.privacy.value, sorted(requirements.authorized_cloud_models),
                  requirements.minimum_quality, sorted(requirements.capabilities)]
        plan = WorkflowPlan((WorkflowTask('answer', request.message,
                            context=json.dumps([reference, policy, "secure-tools-v1"] if self.tool_runner else [reference, policy])),))
        async def execute(task, dependencies):
            if self.tool_runner is not None:
                answer = await self.tool_runner(request, context, reference, requirements)
            else:
                answer = await self.runner(task.task, reference, requirements)
            if not isinstance(answer, str) or not answer.strip():
                raise ProviderError('Empty agent response')
            return answer
        result = await self.executor.run(plan,
            scope=scope_key(context.principal_id, request.session_id),
            workflow_id=request.workflow_id, execute=execute,
            authorized=lambda task: True, reuse_completed=self.tool_runner is None)
        if result.status != 'completed':
            raise ProviderError('Durable workflow requires recovery or intervention')
        return result.outputs['answer']


class DurableToolGateway(SecurityGateway):
    """Trusted caller supplies a stable logical operation ID, never the model.

    The existing gateway checks authorization before every reservation or replay.
    Only verified local tools may be registered by the caller.
    """
    def __init__(self, backend, policy, rules, audit, executor, *, session_id, workflow_id):
        super().__init__(backend, policy, rules, audit)
        if not session_id or not workflow_id:
            raise ValueError('Session and workflow required')
        self.executor = executor
        self.session_id = session_id
        self.workflow_id = workflow_id

    async def execute_operation(self, context, operation_id, name, arguments):
        if not isinstance(operation_id, str) or not operation_id.strip():
            raise ValueError('Stable operation ID required')
        snapshot = self.authorize(context, name, arguments)
        key = scope_key(context.principal, self.session_id, self.workflow_id,
                        context.agent, operation_id)
        async def handler(key, args):
            return {'value': await super(DurableToolGateway, self).execute(context, name, args)}
        result = await self.executor.execute(key, name, snapshot, handler)
        return result['value']

    async def execute(self, context, name, arguments):
        raise PermissionError('Explicit durable operation identity required')
