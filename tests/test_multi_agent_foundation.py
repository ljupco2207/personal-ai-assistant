import asyncio
from dataclasses import replace, FrozenInstanceError
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
import pytest
from personal_ai_assistant.multi_agent import (
    AgentConfig, AgentRole, AgentStatus, AgentRequest, AgentResult, AgentRegistry, SpecializedAgent,
)
from personal_ai_assistant.capstone.agent import Agent, AgentTimeoutError
from personal_ai_assistant.capstone.tool_setup import build_tool_registry

@pytest.fixture
def config():
    return AgentConfig("research", AgentRole.RESEARCH, "test-model", "Research specialist")

@pytest.mark.parametrize("field,value", [("name","Bad Name"),("role","research"),("model"," "),("system_prompt",""),("max_steps",0),("max_steps",True),("max_output_tokens",1.5),("timeout_seconds",0),("timeout_seconds",float("nan")),("timeout_seconds",True)])
def test_invalid_config(config,field,value):
    with pytest.raises(ValueError):
        replace(config, **{field:value})

def test_config_immutable(config):
    with pytest.raises(FrozenInstanceError):
        config.name = "other"

@pytest.mark.parametrize("kwargs", [{"task":" "},{"task":"x","context":None},{"task":"x","request_id":""}])
def test_invalid_request(kwargs):
    with pytest.raises(ValueError):
        AgentRequest(**kwargs)

def test_unique_requests():
    assert AgentRequest("x").request_id != AgentRequest("x").request_id

@pytest.mark.parametrize("kwargs", [{"output":None},{"error_code":"bad"},{"duration_ms":-1},{"duration_ms":float("inf")},{"status":AgentStatus.FAILED},{"status":"success"}])
def test_invalid_result(kwargs):
    values=dict(request_id="id",agent_name="a",status=AgentStatus.SUCCESS,duration_ms=1,output="ok")
    values.update(kwargs)
    with pytest.raises(ValueError):
        AgentResult(**values)

def test_registry(config):
    a=SpecializedAgent(AsyncMock(),config)
    b=SpecializedAgent(AsyncMock(),replace(config,name="other"))
    registry=AgentRegistry()
    registry.register(a)
    registry.register(b)
    assert registry.get("research") is a
    assert registry.find_by_role(AgentRole.RESEARCH)==(a,b)
    assert registry.list_agents()==(a,b)
    assert registry.find_by_role(AgentRole.TASK)==()
    with pytest.raises(ValueError): registry.register(a)
    with pytest.raises(KeyError): registry.get("missing")

@pytest.mark.asyncio
async def test_isolation_and_success(config):
    engine=MagicMock()
    engine.run=AsyncMock(return_value="ok")
    agent=SpecializedAgent(engine,config)
    requests=[AgentRequest("task", "reference") for _ in range(2)]
    results=await asyncio.gather(*(agent.run(r) for r in requests))
    assert all(r.is_success and r.output=="ok" for r in results)
    assert [r.request_id for r in results]==[r.request_id for r in requests]
    calls=engine.run.await_args_list
    assert calls[0].kwargs["conversation"].id != calls[1].kwargs["conversation"].id
    assert "reference" in calls[0].kwargs["user_message"]

@pytest.mark.asyncio
@pytest.mark.parametrize("error,status", [(RuntimeError("secret"),AgentStatus.FAILED),(AgentTimeoutError("deadline"),AgentStatus.TIMEOUT),(TimeoutError("upstream"),AgentStatus.FAILED)])
async def test_failure(config,error,status):
    engine=MagicMock(run=AsyncMock(side_effect=error))
    result=await SpecializedAgent(engine,config).run(AgentRequest("task"))
    assert result.status==status and result.output is None
    assert result.error_code==type(error).__name__

@pytest.mark.asyncio
async def test_deadline(config):
    async def slow(**kwargs): await asyncio.sleep(1)
    engine=MagicMock(run=AsyncMock(side_effect=slow))
    result=await SpecializedAgent(engine,replace(config,timeout_seconds=.01)).run(AgentRequest("task"))
    assert result.status==AgentStatus.TIMEOUT

@pytest.mark.asyncio
async def test_cancel(config):
    engine=MagicMock(run=AsyncMock(side_effect=asyncio.CancelledError))
    with pytest.raises(asyncio.CancelledError):
        await SpecializedAgent(engine,config).run(AgentRequest("task"))

@pytest.mark.asyncio
@pytest.mark.parametrize("prompt", [None,"Research specialist"])
async def test_engine_prompt(prompt):
    client=MagicMock()
    client.messages.create=AsyncMock(return_value=SimpleNamespace(stop_reason="end_turn",content=[SimpleNamespace(type="text",text="ok")]))
    agent=Agent(client=client,registry=build_tool_registry(),system_prompt=prompt)
    assert await agent.run("task")=="ok"
    actual=client.messages.create.await_args.kwargs["system"]
    assert Agent.SYSTEM_PROMPT in actual
    if prompt is None: assert actual==Agent.SYSTEM_PROMPT
    else: assert prompt in actual
