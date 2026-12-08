import asyncio
from personal_ai_assistant.evaluation.rag_quality import RAGQualityEvaluator, RAGOutput
from personal_ai_assistant.evaluation.response_quality import ResponseAssessment
from personal_ai_assistant.evaluation.evaluation_case import EvaluationCase


class DemoJudge:
    async def assess(self, case, output):
        return ResponseAssessment({'correctness': float(output.answer == case.expected_output), 'faithfulness': 1.0})


async def main():
    case = EvaluationCase('vacation', 'Annual vacation?', '25 days')
    evaluator = RAGQualityEvaluator(DemoJudge(), {case.id: {'policy': 3}}, {'recall': 1.0}, {'correctness': 1.0, 'faithfulness': 0.9}, k=2)
    for ids, answer in [(('policy',), '25 days'), (('other',), '25 days'), (('policy',), '20 days'), (('other',), '20 days')]:
        report = await evaluator.assess(case, RAGOutput(ids, 'Simulated context', answer))
        print(report.failure_type.value, 'recall:', report.retrieval['recall'], 'correctness:', report.generation['correctness'])


if __name__ == '__main__':
    asyncio.run(main())
