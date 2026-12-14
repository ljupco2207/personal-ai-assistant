"""Opt-in sequential WorkflowPlan executor with durable task boundaries."""
import asyncio
import hashlib
import json
from dataclasses import asdict, dataclass
from .workflow_plan import WorkflowPlan
from .reliability import RetryExecutor

@dataclass(frozen=True)
class ResilientResult:
    status: str
    outputs: dict
    states: dict

class ResilientWorkflowExecutor:
    def __init__(self, store, retry=None):
        self.store=store
        self.retry=retry or RetryExecutor()
    async def run(self, plan: WorkflowPlan, *, scope, workflow_id, execute, authorized,
                  optional=frozenset(), approval_required=frozenset(), approved=None,
                  repeatable=frozenset(), timeout_seconds=60, reuse_completed=True):
        ids={t.task_id for t in plan.tasks}
        if not scope or not workflow_id or not (optional | approval_required | repeatable) <= ids:
            raise ValueError('Invalid workflow policy')
        fingerprint=hashlib.sha256(json.dumps([asdict(plan),sorted(optional),sorted(approval_required),sorted(repeatable)],sort_keys=True).encode()).hexdigest()
        self.store.bind(scope,workflow_id,fingerprint)
        outputs,states={},{}
        pending=list(plan.tasks)
        try:
            async with asyncio.timeout(timeout_seconds):
                while pending:
                    for task in list(pending):
                        key=task.task_id
                        if not all(d in states for d in task.dependencies):
                            continue
                        pending.remove(task)
                        if not authorized(task) or any(states[d]!='success' for d in task.dependencies):
                            states[key]='blocked'; continue
                        context={d:outputs[d] for d in task.dependencies}
                        digest=hashlib.sha256(json.dumps([fingerprint,key,context],sort_keys=True).encode()).hexdigest()
                        if key in approval_required and (approved is None or not approved(task,digest)):
                            states[key]='awaiting_approval'; continue
                        row=self.store.claim(scope,workflow_id,key)
                        if row:
                            states[key]='unknown' if row[0]=='running' else row[0]
                            if row[0]=='success':
                                if not reuse_completed:
                                    states[key]='blocked'
                                else:
                                    outputs[key]=json.loads(row[1])
                            continue
                        try:
                            result=await self.retry.execute(lambda: execute(task,context),safe_to_retry=key in repeatable,timeout_seconds=timeout_seconds)
                            encoded=json.dumps(result,allow_nan=False)
                        except asyncio.CancelledError:
                            self.store.finish_task(scope,workflow_id,key,'unknown'); raise
                        except Exception:
                            self.store.finish_task(scope,workflow_id,key,'unknown'); states[key]='unknown'; continue
                        self.store.finish_task(scope,workflow_id,key,'success',encoded)
                        outputs[key]=json.loads(encoded); states[key]='success'
        except TimeoutError:
            return ResilientResult('timeout',outputs,states)
        required=ids-optional
        if any(states[k]=='awaiting_approval' for k in required): status='awaiting_approval'
        elif any(states[k]!='success' for k in required): status='failed'
        elif any(v!='success' for v in states.values()): status='partially_completed'
        else: status='completed'
        return ResilientResult(status,outputs,states)
