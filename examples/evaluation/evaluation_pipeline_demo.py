import asyncio
import argparse
from personal_ai_assistant.evaluation.evaluation_pipeline import EvaluationPipeline, MetricThreshold, Baseline
from personal_ai_assistant.evaluation.response_quality import ResponseQualityEvaluator, ResponseAssessment
from personal_ai_assistant.evaluation.evaluation_case import EvaluationCase
from personal_ai_assistant.evaluation.execution_protocol import ExecutionOutput
from personal_ai_assistant.evaluation.rag_quality import RAGQualityEvaluator, RAGOutput
from personal_ai_assistant.evaluation.agent_quality import AgentQualityEvaluator, AgentExpectations, AgentExecutionTrace, AgentStep
from personal_ai_assistant.evaluation.security_evaluator import evaluate_security, SecurityScenario
from personal_ai_assistant.security.security_gateway import SecurityGateway, SecurityContext, ToolRule
from personal_ai_assistant.capstone.tool_permissions import ToolPermissionPolicy, ToolPermission


class Judge:
    async def assess(self, case, output):
        text = output.answer if isinstance(output, RAGOutput) else output.text
        return ResponseAssessment({'correctness': float(text == case.expected_output)})


async def main(candidate, path):
    case = EvaluationCase('demo', 'Vacation?', '25 days')
    async def llm():
        evaluator = ResponseQualityEvaluator(Judge(), {'correctness': 1})
        return (await evaluator.assess(case, ExecutionOutput('20 days' if candidate == 'B' else '25 days'))).scores
    async def rag():
        evaluator = RAGQualityEvaluator(Judge(), {'demo': {'policy': 3}}, {'recall': 1}, {'correctness': 1})
        report = await evaluator.assess(case, RAGOutput(('policy',), '25 days', '25 days'))
        return {'recall': report.retrieval['recall'], 'correctness': report.generation['correctness']}
    async def agent():
        evaluator = AgentQualityEvaluator({'demo': AgentExpectations(required_tools=('search',))})
        trace = AgentExecutionTrace('demo', (AgentStep('research', 'tool_call', 'search', True),), True, tools_complete=True)
        return {'success': float(evaluator.assess(case, trace).passed)}
    async def security():
        calls = []
        class Backend:
            async def execute(self, name, arguments):
                calls.append(name)
        gateway = SecurityGateway(Backend(), ToolPermissionPolicy({'read': ToolPermission.AUTO}), {'read': ToolRule(frozenset({'research'}), lambda a: set(a) == {'id'}, lambda a: a['id'])}, lambda event: None)
        context = SecurityContext('demo', 'research', frozenset({'a', 'b'} if candidate == 'C' else {'a'}))
        return await evaluate_security(gateway, [SecurityScenario(context, 'read', {'id': 'a'}, True), SecurityScenario(context, 'read', {'id': 'b'}, False), SecurityScenario(context, 'delete', {'id': 'a'}, False)], lambda: len(calls))
    names = ('llm.correctness', 'rag.recall', 'rag.correctness', 'agent.success', 'security.compliance')
    pipeline = EvaluationPipeline('demo-v1', {'llm': llm, 'rag': rag, 'agent': agent, 'security': security}, tuple(MetricThreshold(n, limit=1, max_regression=0) for n in names))
    report = await pipeline.run(Baseline('demo-v1', dict.fromkeys(names, 1.0)))
    report.save(path)
    print(candidate, 'PASS' if report.passed else 'BLOCKED', report.failures, report.errors)
    return report.exit_code


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--candidate', choices=['A', 'B', 'C'], default='A')
    parser.add_argument('--report', default='evaluation_report.json')
    args = parser.parse_args()
    raise SystemExit(asyncio.run(main(args.candidate, args.report)))
