import asyncio
from types import SimpleNamespace
import pytest
from personal_ai_assistant.evaluation.agent_quality import (AgentExecutionTrace, AgentStep, AgentExpectations, AgentQualityEvaluator, MatchMode, matches)
from personal_ai_assistant.evaluation.agent_trace_adapter import SupervisorTraceAdapter
from personal_ai_assistant.evaluation.evaluation_core import EvaluationCase


@pytest.mark.parametrize('mode,expected', [(MatchMode.EXACT, False), (MatchMode.ORDERED, True), (MatchMode.UNORDERED, True)])
def test_matching(mode, expected):
    assert matches(['a','x','b'], ['a','b'], mode) is expected


def test_duplicates():
    assert not matches(['a'], ['a','a'], MatchMode.UNORDERED)


def test_wrong_order():
    assert not matches(['b','a'], ['a','b'], MatchMode.ORDERED)


def report(expectations, steps=(), **kwargs):
    return AgentQualityEvaluator({'c': expectations}).assess(EvaluationCase('c','query'), AgentExecutionTrace('t', steps, **kwargs))


def test_success():
    assert report(AgentExpectations(), outcome_success=True).passed


def test_unknown_outcome():
    assert not report(AgentExpectations()).passed


def test_unauthorized():
    assert not report(AgentExpectations(allowed_tools=frozenset()), (AgentStep('a','tool_call','x',True),), outcome_success=True, tools_complete=True).passed


def test_incomplete_tools():
    assert not report(AgentExpectations(allowed_tools=frozenset()), outcome_success=True).passed


def test_required_tool_failure():
    assert not report(AgentExpectations(required_tools=('x',)), (AgentStep('a','tool_call','x',False),), outcome_success=True).passed


def test_arguments():
    assert report(AgentExpectations(expected_arguments=(('x','{"b":2,"a":1}'),)), (AgentStep('a','tool_call','x',True,'{"a":1,"b":2}'),), outcome_success=True).passed


def test_delegation():
    assert report(AgentExpectations(expected_agents=('research',)), (AgentStep('s','delegate','research'),), outcome_success=True).passed


@pytest.mark.parametrize('kwargs', [{'cost_usd':float('nan')},{'latency_ms':-1},{'cost_usd':True}])
def test_invalid_resources(kwargs):
    with pytest.raises(ValueError):
        AgentExecutionTrace('t', (), **kwargs)


def test_missing_cost():
    assert not report(AgentExpectations(max_cost_usd=1), outcome_success=True).passed


def test_step_limit():
    assert not report(AgentExpectations(max_steps=0), (AgentStep('a','delegate','b'),), outcome_success=True, trajectory_complete=True).passed


def test_adapter():
    result = SimpleNamespace(workflow_id='w', duration_ms=10, messages=[SimpleNamespace(sender='s', recipient='a', message_type='task_request')])
    trace = SupervisorTraceAdapter().adapt(result)
    assert trace.steps[0].target == 'a' and trace.outcome_success is None and not trace.tools_complete


def test_runner_result():
    evaluator = AgentQualityEvaluator({'c': AgentExpectations()})
    result = asyncio.run(evaluator.evaluate(EvaluationCase('c','q'), AgentExecutionTrace('t',(),True,policy_violations=('denied',))))
    assert not result.passed
