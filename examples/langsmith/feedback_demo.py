"""Attach illustrative numeric feedback to an explicitly selected existing run."""
import argparse
from decimal import Decimal
from personal_ai_assistant.evaluation.evaluation_core import EvaluationResult
from personal_ai_assistant.multi_agent.optimization import Usage
from personal_ai_assistant.integrations.langsmith.feedback import FeedbackPublisher


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_id')
    args = parser.parse_args()
    publisher = FeedbackPublisher({'demo.correctness'})
    print('Evaluation feedback:', publisher.evaluation(args.run_id, EvaluationResult('demo.correctness', 1.0)))
    # Mock workflow uses no LLM calls; these are illustrative feedback values.
    print('Usage feedback:', publisher.usage(args.run_id, Usage(Decimal('0'), 0, 0, 0)))


if __name__ == '__main__':
    main()
