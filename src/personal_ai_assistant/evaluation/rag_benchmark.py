
from personal_ai_assistant.evaluation.evaluation_dataset import (
    EvaluationDataset,
    EvaluationSample,
)


def build_rag_benchmark() -> EvaluationDataset:

    return EvaluationDataset(
        name="Personal Assistant RAG Benchmark v1",
        samples=(

            # Exact keyword queries

            EvaluationSample(
                query="Sendable",
                relevance={"swift_concurrency.md": 3},
                category="keyword"
            ),

            EvaluationSample(
                query="pytest fixtures",
                relevance={"python_testing.md": 3},
                category="keyword"
            ),

            EvaluationSample(
                query="MainActor",
                relevance={"swift_concurrency.md": 3},
                category="keyword"
            ),

            EvaluationSample(
                query="Embeddings",
                relevance={"ai_engineering.md": 3},
                category="keyword"
            ),

            # Semantic queries

            EvaluationSample(
                query="How can I prevent data races?",
                relevance={"swift_concurrency.md": 3},
                category="semantic"
            ),

            EvaluationSample(
                query="How do I isolate dependencies in unit tests?",
                relevance={"python_testing.md": 3},
                category="semantic"
            ),

            EvaluationSample(
                query="How can an LLM retrieve external knowledge?",
                relevance={"ai_engineering.md": 3},
                category="semantic"
            ),

            EvaluationSample(
                query="How can I reuse test setup across tests?",
                relevance={"python_testing.md": 3},
                category="semantic"
            ),

            # Paraphrased queries

            EvaluationSample(
                query="How can I safely update the UI?",
                relevance={"swift_concurrency.md": 3},
                category="paraphrase"
            ),

            EvaluationSample(
                query="How can text be represented numerically?",
                relevance={"ai_engineering.md": 3},
                category="paraphrase"
            ),

            EvaluationSample(
                query="How can I test code with fake dependencies?",
                relevance={"python_testing.md": 3},
                category="paraphrase"
            ),

            # Project-specific queries

            EvaluationSample(
                query="What features have we implemented in our assistant?",
                relevance={"project_notes.md": 3},
                category="project"
            ),

            EvaluationSample(
                query="What programming language does our assistant use?",
                relevance={"project_notes.md": 3},
                category="project"
            ),

            # Multiple relevant documents

            EvaluationSample(
                query="What are AI agents and how does our assistant use them?",
                relevance={
                    "ai_engineering.md": 3,
                    "project_notes.md": 3
                },
                category="multi_document"
            ),

            EvaluationSample(
                query="How do we test our Python assistant?",
                relevance={
                    "python_testing.md": 3,
                    "project_notes.md": 2
                },
                category="multi_document"
            ),

            # Unanswerable queries

            EvaluationSample(
                query="What is Qdrant?",
                relevance={},
                category="unanswerable"
            ),

            EvaluationSample(
                query="How do I deploy Kubernetes?",
                relevance={},
                category="unanswerable"
            ),

            EvaluationSample(
                query="What is Bitcoin mining?",
                relevance={},
                category="unanswerable"
            ),

            EvaluationSample(
                query="How does PostgreSQL replication work?",
                relevance={},
                category="unanswerable"
            ),

            EvaluationSample(
                query="What is the capital of Japan?",
                relevance={},
                category="unanswerable"
            ),
        )
    )
