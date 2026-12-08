import asyncio
from personal_ai_assistant.evaluation.response_quality import ClaimAssessment, ClaimStatus, ResponseAssessment, ResponseQualityEvaluator
from personal_ai_assistant.evaluation.evaluation_case import EvaluationCase
from personal_ai_assistant.evaluation.execution_protocol import ExecutionOutput

class DemoJudge:
    async def assess(self, case, output):
        return ResponseAssessment({'correctness': .75, 'relevance': 1.0}, (
            ClaimAssessment('Python was released in 1991', ClaimStatus.SUPPORTED, 'Reference: first released in 1991'),
            ClaimAssessment('Python was created by Google', ClaimStatus.CONTRADICTED, 'Reference: created by Guido van Rossum'),
        ))

async def main():
    evaluator = ResponseQualityEvaluator(DemoJudge(), {'correctness': .9, 'claim_support': .95})
    case = EvaluationCase('python', 'Describe Python history')
    output = ExecutionOutput('Python was released in 1991 and created by Google.')
    assessment = await evaluator.assess(case, output)
    print('Claim support:', assessment.claim_support)
    print('Unsupported:', assessment.unsupported_claims)
    print(await evaluator.evaluate(case, output))

if __name__ == '__main__':
    asyncio.run(main())
