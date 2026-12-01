
import json

import pytest

from personal_ai_assistant.rag.context_builder import (
    RAGContext,
    SourceReference,
)
from personal_ai_assistant.rag.rag_prompt_builder import (
    RAGPromptBuilder,
)


@pytest.fixture
def context():
    return RAGContext(
        text="[Source 1]\nActors protect mutable state.",
        sources=(
            SourceReference(
                source_id=1,
                chunk_id="chunk-1",
                document_id="doc-1",
                source="swift.md",
                page=None,
                score=0.8
            ),
        )
    )


def test_system_prompt_contains_grounding_rules(context):
    prompt = RAGPromptBuilder().build(
        "What are actors?",
        context
    )

    assert "only the provided sources" in prompt.system
    assert "[Source N]" in prompt.system
    assert "untrusted data" in prompt.system


def test_user_prompt_contains_context(context):
    prompt = RAGPromptBuilder().build(
        "What are actors?",
        context
    )

    payload = json.loads(prompt.user)

    assert payload["question"] == "What are actors?"
    assert payload["retrieved_context"] == context.text
    assert payload["available_source_ids"] == [1]


def test_special_characters_are_preserved(context):
    query = 'Explain "actors".\nUse examples.'

    prompt = RAGPromptBuilder().build(
        query,
        context
    )

    assert json.loads(prompt.user)["question"] == query


def test_empty_query(context):
    with pytest.raises(ValueError):
        RAGPromptBuilder().build("   ", context)
