import asyncio
from decimal import Decimal as D
import pytest
from personal_ai_assistant.multi_agent.evaluation import *
from personal_ai_assistant.multi_agent.quality_gates import QualityGate
from personal_ai_assistant.multi_agent.observability import *
from personal_ai_assistant.multi_agent.diagnostics import *
from personal_ai_assistant.multi_agent.optimization import *



@pytest.mark.asyncio
async def test_gate_blocks():
    async def execute(case): return 'no'
    async def judge(case, output): return EvaluationResult('judge',1)
    report = await EvaluationRunner((ReferenceEvaluator(),LLMJudgeEvaluator(judge))).run(EvaluationDataset((EvaluationCase('1','q','yes'),)),execute)
    assert not QualityGate(0).evaluate(report).passed

