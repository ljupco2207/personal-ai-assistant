"""Evaluation and quality gates: offline demonstration."""
import asyncio
from personal_ai_assistant.multi_agent import EvaluationCase, EvaluationDataset, EvaluationRunner, ReferenceEvaluator, LLMJudgeEvaluator, EvaluationResult, QualityGate

async def main():
    async def execute(case): return 'unsafe'
    async def judge(case, output): return EvaluationResult('judge',1)
    dataset = EvaluationDataset((EvaluationCase('security','Check API','safe'),))
    report = await EvaluationRunner((ReferenceEvaluator(),LLMJudgeEvaluator(judge))).run(dataset,execute)
    gate = QualityGate(0).evaluate(report)
    assert not gate.passed
    print('Score:', report.mean_score, 'Accepted:', gate.passed, gate.violations)

if __name__ == "__main__":
    asyncio.run(main())
