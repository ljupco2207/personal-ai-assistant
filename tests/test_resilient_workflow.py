import asyncio
import pytest
from personal_ai_assistant.multi_agent.persistence import SQLiteStore
from personal_ai_assistant.multi_agent.resilient_workflow import ResilientWorkflowExecutor
from personal_ai_assistant.multi_agent.workflow_plan import WorkflowPlan
from personal_ai_assistant.multi_agent.workflow_task import WorkflowTask
from personal_ai_assistant.multi_agent.recovery import IdempotencyManager

def test_durable_idempotency(tmp_path):
    async def scenario():
        calls=[]
        async def op(key): calls.append(key); return {'ok':True}
        for _ in range(2):
            assert await IdempotencyManager(SQLiteStore(tmp_path/'db')).execute(scope='u',key='k',operation_name='op',payload={},operation=op)=={'ok':True}
        assert calls==['k']
    asyncio.run(scenario())

def test_resume_approval_and_optional(tmp_path):
    async def scenario():
        plan=WorkflowPlan((WorkflowTask('research','research'),WorkflowTask('deploy','deploy',('research',)),WorkflowTask('art','art')))
        calls=[]
        async def op(task,ctx): calls.append(task.task_id); return 'ok'
        args=dict(scope='u',workflow_id='w',execute=op,authorized=lambda t:t.task_id!='art',optional={'art'},approval_required={'deploy'})
        result=await ResilientWorkflowExecutor(SQLiteStore(tmp_path/'db')).run(plan,**args)
        assert result.status=='awaiting_approval'
        result=await ResilientWorkflowExecutor(SQLiteStore(tmp_path/'db')).run(plan,**args,approved=lambda t,h:True)
        assert result.status=='partially_completed'
        assert calls==['research','deploy']
    asyncio.run(scenario())

def test_interrupted_task_blocks_dependents(tmp_path):
    async def scenario():
        store=SQLiteStore(tmp_path/'db'); store.claim('u','w','security')
        plan=WorkflowPlan((WorkflowTask('security','check'),WorkflowTask('deploy','deploy',('security',))))
        async def op(*args): pytest.fail('must not execute')
        result=await ResilientWorkflowExecutor(store).run(plan,scope='u',workflow_id='w',execute=op,authorized=lambda t:True)
        assert result.status=='failed' and result.states=={'security':'unknown','deploy':'blocked'}
    asyncio.run(scenario())

def test_manifest_conflict(tmp_path):
    store=SQLiteStore(tmp_path/'db'); store.bind('u','w','a')
    with pytest.raises(ValueError): store.bind('u','w','b')
