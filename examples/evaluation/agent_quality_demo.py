import asyncio
from personal_ai_assistant.evaluation.agent_quality import AgentExecutionTrace, AgentStep, AgentExpectations, AgentQualityEvaluator
from personal_ai_assistant.evaluation.evaluation_core import EvaluationCase


async def main():
    case = EvaluationCase('demo', 'Search documents')
    evaluator = AgentQualityEvaluator({'demo': AgentExpectations(required_tools=('search',), allowed_tools=frozenset({'search'}), max_steps=3)})
    for name, steps in [('valid', (AgentStep('research', 'tool_call', 'search', True),)), ('unauthorized', (AgentStep('research', 'tool_call', 'search', True), AgentStep('research', 'tool_call', 'delete', True)))]:
        trace = AgentExecutionTrace(name, steps, True, tools_complete=True, trajectory_complete=True)
        print(name, await evaluator.evaluate(case, trace))


if __name__ == '__main__':
    asyncio.run(main())
