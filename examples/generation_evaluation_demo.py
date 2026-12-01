
import asyncio
import os
from pathlib import Path

from anthropic import AsyncAnthropic
from dotenv import load_dotenv

from personal_ai_assistant.evaluation.generation_models import (
    GenerationSample,
    GenerationEvaluationResult,
    MetricScore,
)
from personal_ai_assistant.evaluation.generation_judge import (
    LLMGenerationJudge,
)
from personal_ai_assistant.evaluation.generation_evaluator import (
    GenerationEvaluator,
)


def print_metric(
    name: str,
    metric: MetricScore | None
) -> None:

    if metric is None:
        print(f"{name}: N/A")
        return

    print(f"{name}: {metric.score:.2f}")
    print(f"  Explanation: {metric.explanation}")


def print_result(
    result: GenerationEvaluationResult
) -> None:

    print("\n" + "=" * 60)
    print(f"Query: {result.query}")
    print("=" * 60)

    deterministic = result.deterministic
    judge = result.judge

    print("\nDeterministic metrics")

    print(f"Citations: {deterministic.cited_source_ids}")
    print(f"Invalid citations: {deterministic.invalid_source_ids}")

    validity = deterministic.citation_validity

    if validity is not None:
        print(f"Citation validity: {validity:.1%}")
    else:
        print("Citation validity: N/A")

    print(f"Has citations: {deterministic.has_citations}")
    print(f"Total tokens: {deterministic.total_tokens}")
    print(f"Latency: {deterministic.latency_ms:.2f} ms")

    print("\nLLM judge metrics")

    print_metric("Faithfulness", judge.faithfulness)
    print_metric("Correctness", judge.correctness)
    print_metric("Relevance", judge.relevance)
    print_metric("Completeness", judge.completeness)
    print_metric("Citation support", judge.citation_support)

    print(f"\nAbstained: {judge.abstained}")
    print(f"Correct abstention behavior: {result.correct_abstention}")


def build_samples() -> list[GenerationSample]:

    context = """
[Source 1]
Swift actors protect isolated mutable state.
Sendable describes values that can safely cross
concurrency boundaries.

[Source 2]
MainActor isolates operations to the main actor.
"""

    expected_answer = (
        "Swift actors protect isolated mutable state, "
        "while Sendable helps ensure values can safely "
        "cross concurrency boundaries."
    )

    return [

        # Sample 1: Grounded and correct

        GenerationSample(
            query="How can Swift prevent data races?",
            context=context,
            answer=(
                "Swift actors protect isolated mutable state. "
                "Sendable helps values safely cross "
                "concurrency boundaries [Source 1]."
            ),
            expected_answer=expected_answer,
            available_source_ids=(1, 2)
        ),

        # Sample 2: Unsupported factual claims

        GenerationSample(
            query="How can Swift prevent data races?",
            context=context,
            answer=(
                "Swift actors protect isolated mutable state "
                "[Source 1]. They also improve performance "
                "by 50% and eliminate every concurrency bug "
                "[Source 2]."
            ),
            expected_answer=expected_answer,
            available_source_ids=(1, 2)
        ),

        # Sample 3: Invalid citation

        GenerationSample(
            query="How can Swift prevent data races?",
            context=context,
            answer=(
                "Swift actors protect isolated mutable state. "
                "Sendable helps values safely cross "
                "concurrency boundaries [Source 99]."
            ),
            expected_answer=expected_answer,
            available_source_ids=(1, 2)
        ),

        # Sample 4: Correct abstention

        GenerationSample(
            query="What is Qdrant?",
            context=context,
            answer=(
                "I don't have enough information in the "
                "available documents to answer this question."
            ),
            is_answerable=False,
            available_source_ids=(1, 2)
        ),

        # Sample 5: Faithful but outdated

        GenerationSample(
            query="How many vacation days do employees have?",
            context=(
                "[Source 1]\n"
                "Employees have 20 vacation days."
            ),
            answer=(
                "Employees have 20 vacation days [Source 1]."
            ),
            expected_answer=(
                "Employees currently have 25 vacation days."
            ),
            available_source_ids=(1,)
        ),
    ]


async def main() -> None:

    root = Path(__file__).resolve().parents[1]

    load_dotenv(root / ".env")

    api_key = os.getenv("ANTHROPIC_API_KEY")

    if not api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is missing"
        )

    async with AsyncAnthropic(api_key=api_key) as client:

        judge = LLMGenerationJudge(client=client)

        evaluator = GenerationEvaluator(
            judge=judge
        )

        samples = build_samples()

        print("RAG Generation Evaluation")
        print(f"Total samples: {len(samples)}")

        for index, sample in enumerate(samples, start=1):

            print(f"\nEvaluating sample {index}...")

            result = await evaluator.evaluate(sample)

            print_result(result)

    print("\nGeneration evaluation completed.")


if __name__ == "__main__":
    asyncio.run(main())
