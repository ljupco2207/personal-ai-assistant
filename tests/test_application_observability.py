import asyncio
import pytest
from personal_ai_assistant.capstone.observability import execution_scope, current_run_id, record_answer_model
from test_application_service import setup, context
from personal_ai_assistant.application import ApplicationRequest, ExecutionMode

@pytest.mark.asyncio
async def test_agent_reports_actual_model(setup):
    app,local,cloud,storage=setup
    result=await app.execute(ApplicationRequest('Explain Python','s',ExecutionMode.AGENT),context())
    assert result.model_names == (('local',) if local.calls else ('cloud',))
    assert current_run_id.get() is None

@pytest.mark.asyncio
async def test_execution_scope_isolation():
    async def run(name):
        with execution_scope(name) as models:
            await asyncio.sleep(0)
            assert current_run_id.get()==name
            record_answer_model(name)
            record_answer_model(name)
            return models
    assert await asyncio.gather(run('a'),run('b'))==[['a'],['b']]
    assert current_run_id.get() is None
