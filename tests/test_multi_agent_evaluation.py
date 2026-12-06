import asyncio
from decimal import Decimal as D
import pytest
from personal_ai_assistant.multi_agent.evaluation import *
from personal_ai_assistant.multi_agent.quality_gates import QualityGate
from personal_ai_assistant.multi_agent.observability import *
from personal_ai_assistant.multi_agent.diagnostics import *
from personal_ai_assistant.multi_agent.optimization import *



def test_dataset():
    with pytest.raises(ValueError): EvaluationDataset(())


def test_invalid_score():
    with pytest.raises(ValueError): EvaluationResult('x',float('nan'))


@pytest.mark.asyncio
async def test_evaluation():
    async def execute(case): return 'yes'
    dataset = EvaluationDataset((EvaluationCase('1','q','yes'),))
    report = await EvaluationRunner((ReferenceEvaluator(),)).run(dataset,execute)
    assert QualityGate().evaluate(report).passed


@pytest.mark.asyncio
async def test_execution_error():
    async def execute(case): raise RuntimeError('secret')
    report = await EvaluationRunner((ReferenceEvaluator(),)).run(EvaluationDataset((EvaluationCase('1','q'),)),execute)
    assert report.cases[0].errors == ('execution_failed',)
    assert not QualityGate().evaluate(report).passed

