
from personal_ai_assistant.evaluation.evaluation_dataset import (
    EvaluationDataset,
    EvaluationSample,
)


def build_generation_benchmark() -> EvaluationDataset:

    return EvaluationDataset(
        name="Personal Assistant Generation Benchmark v1",
        samples=(
            EvaluationSample(
                query="How can Swift prevent data races?",
                relevance={"swift_concurrency.md": 3},
                category="semantic",
                expected_answer=(
                    "Actors isolate mutable state, and Sendable "
                    "helps ensure values can safely cross "
                    "concurrency boundaries."
                ),
            ),
            EvaluationSample(
                query="What is MainActor in Swift?",
                relevance={"swift_concurrency.md": 3},
                category="keyword",
                expected_answer=(
                    "MainActor isolates operations to the "
                    "main actor, commonly used for UI updates."
                ),
            ),
            EvaluationSample(
                query="How can I reuse test setup in pytest?",
                relevance={"python_testing.md": 3},
                category="semantic",
                expected_answer=(
                    "Pytest fixtures provide reusable "
                    "test setup and dependencies."
                ),
            ),
            EvaluationSample(
                query="How can I replace real dependencies in tests?",
                relevance={"python_testing.md": 3},
                category="paraphrase",
                expected_answer=(
                    "Mocking allows tests to replace real "
                    "dependencies with controlled test objects."
                ),
            ),
            EvaluationSample(
                query="What are embeddings?",
                relevance={"ai_engineering.md": 3},
                category="keyword",
                expected_answer=(
                    "Embeddings are numerical vector "
                    "representations of data that capture "
                    "semantic information."
                ),
            ),
            EvaluationSample(
                query="How does RAG help an LLM?",
                relevance={"ai_engineering.md": 3},
                category="semantic",
                expected_answer=(
                    "RAG retrieves relevant external knowledge "
                    "and provides it as context to the LLM "
                    "during answer generation."
                ),
            ),
            EvaluationSample(
                query="What programming language does our assistant use?",
                relevance={"project_notes.md": 3},
                category="project",
                expected_answer="The assistant uses Python.",
            ),
            EvaluationSample(
                query="What is Qdrant?",
                relevance={},
                category="unanswerable",
            ),
            EvaluationSample(
                query="How do I deploy Kubernetes?",
                relevance={},
                category="unanswerable",
            ),
            EvaluationSample(
                query="What is the capital of Japan?",
                relevance={},
                category="unanswerable",
            ),
        ),
    )
