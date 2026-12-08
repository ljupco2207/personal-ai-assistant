import asyncio
from tempfile import TemporaryDirectory
from pathlib import Path
from personal_ai_assistant.evaluation.evaluation_case import EvaluationCase
from personal_ai_assistant.evaluation.evaluation_suite import EvaluationSuite
from personal_ai_assistant.evaluation.dataset_store import DatasetStore
from personal_ai_assistant.evaluation.execution_protocol import ExecutionOutput
from personal_ai_assistant.evaluation.rule_based_evaluator import ExpectedBehaviorEvaluator
from personal_ai_assistant.evaluation.evaluation_runner import EvaluationRunner
from personal_ai_assistant.evaluation.evaluation_report import ReportSummary

async def target(case):
    # Simulated target; no model or real tool call.
    return ExecutionOutput('425', ('calculator',))

async def main():
    suite = EvaluationSuite((EvaluationCase('math', '25 * 17', '425', 'calculator'), EvaluationCase('negative', '25 * 17', '426')))
    with TemporaryDirectory() as directory:
        path = Path(directory) / 'cases.jsonl'
        DatasetStore.save(suite, path)
        report = await EvaluationRunner((ExpectedBehaviorEvaluator(),)).run(DatasetStore.load(path), target)
    print(ReportSummary.from_report(report))

if __name__ == '__main__':
    asyncio.run(main())
