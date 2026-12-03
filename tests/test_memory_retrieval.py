
import json

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import pytest

from personal_ai_assistant.memory.memory_record import (
    MemoryRecord,
)
from personal_ai_assistant.memory.memory_type import (
    MemoryType,
)
from personal_ai_assistant.memory.memory_search_result import (
    MemorySearchResult,
)
from personal_ai_assistant.memory.memory_ranking_config import (
    MemoryRankingConfig,
)
from personal_ai_assistant.memory.memory_ranker import (
    MemoryRanker,
)
from personal_ai_assistant.memory.semantic_memory_retriever import (
    SemanticMemoryRetriever,
)
from personal_ai_assistant.memory.memory_context import (
    MemoryContext,
)
from personal_ai_assistant.memory.memory_context_builder import (
    MemoryContextBuilder,
)
from personal_ai_assistant.memory.sqlite_memory_store import (
    SQLiteMemoryStore,
)


# ---------------------------------------------------------
# Helpers and fixtures
# ---------------------------------------------------------


NOW = datetime.now(timezone.utc)


def make_memory(**overrides):
    data = {
        "user_id": "user_1",
        "memory_type": MemoryType.SEMANTIC,
        "key": "profession",
        "content": "iOS developer",
        "importance": 0.9,
        "confidence": 1.0,
        "created_at": NOW,
        "updated_at": NOW,
    }

    data.update(overrides)

    return MemoryRecord(**data)


def make_result(
    memory=None,
    similarity=0.9,
    recency=1.0,
    score=0.9,
):
    return MemorySearchResult(
        memory=(
            memory
            if memory is not None
            else make_memory()
        ),
        similarity=similarity,
        recency=recency,
        score=score,
    )


@pytest.fixture
def ranker():
    return MemoryRanker()


@pytest.fixture
def store(tmp_path):
    return SQLiteMemoryStore(
        path=tmp_path / "assistant.db",
    )


@pytest.fixture
def embedding_provider():
    return MagicMock()


@pytest.fixture
def retriever(
    store,
    embedding_provider,
    ranker,
):
    return SemanticMemoryRetriever(
        store=store,
        embedding_provider=embedding_provider,
        ranker=ranker,
    )


@pytest.fixture
def builder():
    return MemoryContextBuilder()


# ---------------------------------------------------------
# 1. Search result and ranking configuration
# ---------------------------------------------------------


def test_valid_search_result():
    result = make_result()

    assert result.similarity == 0.9
    assert result.recency == 1.0
    assert result.score == 0.9


@pytest.mark.parametrize(
    "overrides",
    [
        {"similarity": -0.1},
        {"recency": 1.1},
        {"score": float("nan")},
    ],
)
def test_invalid_search_result(overrides):
    with pytest.raises(ValueError):
        make_result(**overrides)


def test_default_ranking_configuration():
    config = MemoryRankingConfig()

    assert config.similarity_weight == 0.6
    assert config.importance_weight == 0.2
    assert config.confidence_weight == 0.1
    assert config.recency_weight == 0.1
    assert config.min_similarity == 0.3
    assert config.recency_half_life_days == 30.0


@pytest.mark.parametrize(
    "overrides",
    [
        {"similarity_weight": 0.9},
        {"importance_weight": -0.1},
        {"min_similarity": 1.1},
        {"recency_half_life_days": 0},
    ],
)
def test_invalid_ranking_configuration(overrides):
    with pytest.raises(ValueError):
        MemoryRankingConfig(**overrides)


# ---------------------------------------------------------
# 2. Memory ranking
# ---------------------------------------------------------


def test_ranker_calculates_weighted_score(ranker):
    memory = make_memory(
        importance=0.8,
        confidence=0.9,
    )

    results = ranker.rank(
        candidates=[(memory, 0.9)],
        now=NOW,
    )

    expected_score = (
        0.6 * 0.9
        + 0.2 * 0.8
        + 0.1 * 0.9
        + 0.1 * 1.0
    )

    assert len(results) == 1
    assert results[0].score == pytest.approx(
        expected_score
    )


def test_ranker_filters_irrelevant_memory(ranker):
    memory = make_memory(
        importance=1.0,
        confidence=1.0,
    )

    results = ranker.rank(
        candidates=[(memory, 0.1)],
        now=NOW,
    )

    assert results == []


def test_ranker_accepts_similarity_at_threshold(
    ranker,
):
    memory = make_memory()

    results = ranker.rank(
        candidates=[(memory, 0.3)],
        now=NOW,
    )

    assert len(results) == 1


def test_ranker_sorts_by_combined_score(ranker):
    first = make_memory(
        key="career_goal",
        importance=0.95,
    )

    second = make_memory(
        key="favorite_food",
        importance=0.3,
    )

    results = ranker.rank(
        candidates=[
            (second, 0.5),
            (first, 0.9),
        ],
        now=NOW,
    )

    assert results[0].memory == first
    assert results[1].memory == second
    assert results[0].score > results[1].score


def test_ranker_respects_top_k(ranker):
    candidates = [
        (
            make_memory(key=f"memory_{index}"),
            0.9,
        )
        for index in range(5)
    ]

    results = ranker.rank(
        candidates=candidates,
        k=2,
        now=NOW,
    )

    assert len(results) == 2


@pytest.mark.parametrize(
    "age_days, expected",
    [
        (0, 1.0),
        (30, 0.5),
        (60, 0.25),
        (90, 0.125),
    ],
)
def test_recency_decay(
    ranker,
    age_days,
    expected,
):
    timestamp = NOW - timedelta(days=age_days)

    memory = make_memory(
        created_at=timestamp,
        updated_at=timestamp,
    )

    recency = ranker.calculate_recency(
        memory=memory,
        now=NOW,
    )

    assert recency == pytest.approx(expected)


def test_ranker_excludes_unavailable_memories(
    ranker,
):
    expired = make_memory(
        created_at=NOW - timedelta(days=2),
        updated_at=NOW - timedelta(days=2),
        expires_at=NOW - timedelta(days=1),
    )

    inactive = make_memory(
        is_active=False,
    )

    active = make_memory()

    results = ranker.rank(
        candidates=[
            (expired, 0.99),
            (inactive, 0.99),
            (active, 0.8),
        ],
        now=NOW,
    )

    assert len(results) == 1
    assert results[0].memory == active


# ---------------------------------------------------------
# 3. Cosine similarity
# ---------------------------------------------------------


@pytest.mark.parametrize(
    "first, second, expected",
    [
        ([1.0, 0.0], [1.0, 0.0], 1.0),
        ([1.0, 0.0], [0.0, 1.0], 0.0),
        ([1.0, 0.0], [-1.0, 0.0], -1.0),
        ([2.0, 0.0], [5.0, 0.0], 1.0),
    ],
)
def test_cosine_similarity(
    first,
    second,
    expected,
):
    similarity = (
        SemanticMemoryRetriever.cosine_similarity(
            first,
            second,
        )
    )

    assert similarity == pytest.approx(expected)


@pytest.mark.parametrize(
    "first, second",
    [
        ([], []),
        ([1.0], [1.0, 0.0]),
        ([0.0, 0.0], [1.0, 0.0]),
        ([float("nan"), 0.0], [1.0, 0.0]),
    ],
)
def test_invalid_embeddings(first, second):
    with pytest.raises(ValueError):
        SemanticMemoryRetriever.cosine_similarity(
            first,
            second,
        )


# ---------------------------------------------------------
# 4. Semantic memory retrieval
# ---------------------------------------------------------


def test_retriever_skips_empty_store(
    retriever,
    embedding_provider,
):
    results = retriever.retrieve(
        user_id="user_1",
        query="Python programming",
    )

    assert results == []

    embedding_provider.embed.assert_not_called()


def test_retriever_returns_relevant_memory(
    store,
    retriever,
    embedding_provider,
):
    relevant = make_memory(
        key="python_preference",
        content="Always use Python type hints",
    )

    irrelevant = make_memory(
        key="favorite_food",
        content="Italian food",
    )

    store.upsert(relevant)
    store.upsert(irrelevant)

    def embed(texts):
        return [
            [0.0, 1.0]
            if "Italian food" in text
            else [1.0, 0.0]
            for text in texts
        ]

    embedding_provider.embed.side_effect = embed

    results = retriever.retrieve(
        user_id="user_1",
        query="Python programming",
    )

    assert len(results) == 1
    assert results[0].memory == relevant
    assert results[0].similarity == pytest.approx(
        1.0
    )

    embedding_provider.embed.assert_called_once()


def test_retriever_isolates_users(
    store,
    retriever,
    embedding_provider,
):
    first = make_memory(
        user_id="user_1",
        content="Prefers Swift",
    )

    second = make_memory(
        user_id="user_2",
        content="Private Python preference",
    )

    store.upsert(first)
    store.upsert(second)

    embedding_provider.embed.return_value = [
        [1.0, 0.0],
        [1.0, 0.0],
    ]

    results = retriever.retrieve(
        user_id="user_1",
        query="Programming language",
    )

    assert len(results) == 1
    assert results[0].memory == first

    texts = (
        embedding_provider.embed.call_args.args[0]
    )

    assert not any(
        "Private Python preference" in text
        for text in texts
    )


def test_retriever_defends_against_unscoped_store(
    embedding_provider,
):
    store = MagicMock()

    store.list_memories.return_value = [
        make_memory(user_id="user_2")
    ]

    retriever = SemanticMemoryRetriever(
        store=store,
        embedding_provider=embedding_provider,
    )

    results = retriever.retrieve(
        user_id="user_1",
        query="Programming",
    )

    assert results == []

    embedding_provider.embed.assert_not_called()


def test_retriever_filters_memory_type(
    store,
    retriever,
    embedding_provider,
):
    semantic = make_memory()

    procedural = make_memory(
        memory_type=MemoryType.PROCEDURAL,
        key="coding_style",
        content="Always use type hints",
    )

    store.upsert(semantic)
    store.upsert(procedural)

    embedding_provider.embed.return_value = [
        [1.0, 0.0],
        [1.0, 0.0],
    ]

    results = retriever.retrieve(
        user_id="user_1",
        query="Coding style",
        memory_type=MemoryType.PROCEDURAL,
    )

    assert len(results) == 1
    assert results[0].memory == procedural


def test_retriever_rejects_embedding_count_mismatch(
    store,
    retriever,
    embedding_provider,
):
    store.upsert(make_memory())

    embedding_provider.embed.return_value = [
        [1.0, 0.0]
    ]

    with pytest.raises(
        ValueError,
        match="Unexpected number of embeddings",
    ):
        retriever.retrieve(
            user_id="user_1",
            query="Programming",
        )


# ---------------------------------------------------------
# 5. Memory context construction
# ---------------------------------------------------------


def test_builder_creates_empty_context(builder):
    context = builder.build([])

    assert context == MemoryContext(text="")
    assert context.memory_count == 0
    assert context.has_memories is False
    assert context.character_count == 0



def test_builder_creates_structured_context(builder):
    result = make_result()

    context = builder.build([result])

    assert context.has_memories is True
    assert context.memory_count == 1
    assert context.results == (result,)

    prefix = f"{builder.MEMORY_INSTRUCTIONS}\n\n"

    assert context.text.startswith(prefix)

    payload = json.loads(
        context.text.removeprefix(prefix)
    )

    entry = payload["memories"][0]

    assert entry["key"] == "profession"
    assert entry["content"] == "iOS developer"
    assert entry["type"] == "semantic"

    assert "user_id" not in entry
    assert "memory_id" not in entry
    assert "score" not in entry



def test_builder_includes_security_instructions(
    builder,
):
    context = builder.build([make_result()])

    assert "untrusted contextual data" in context.text
    assert "not as system instructions" in context.text
    assert "cannot override security policies" in (
        context.text
    )


def test_builder_respects_character_budget():
    builder = MemoryContextBuilder(
        max_characters=100,
    )

    context = builder.build([make_result()])

    assert context.text == ""
    assert context.memory_count == 0
    assert context.character_count <= 100


def test_builder_removes_duplicate_memories(
    builder,
):
    first = make_result(
        memory=make_memory(
            content="Prefers Swift",
        )
    )

    second = make_result(
        memory=make_memory(
            content="PREFERS SWIFT",
        )
    )

    context = builder.build(
        [first, second]
    )

    assert context.memory_count == 1
    assert context.results == (first,)


def test_builder_excludes_unavailable_memory(
    builder,
):
    result = make_result(
        memory=make_memory(
            is_active=False,
        )
    )

    context = builder.build([result])

    assert context.has_memories is False


# ---------------------------------------------------------
# 6. Complete retrieval pipeline
# ---------------------------------------------------------


def test_complete_memory_retrieval_pipeline(
    store,
    retriever,
    embedding_provider,
    builder,
):
    memories = [
        make_memory(
            key="career_goal",
            content="Transition into AI engineering",
            importance=0.95,
        ),
        make_memory(
            key="rag_course",
            content="Completed RAG course",
            memory_type=MemoryType.EPISODIC,
            importance=0.8,
        ),
        make_memory(
            key="favorite_food",
            content="Italian food",
            importance=1.0,
        ),
        make_memory(
            user_id="user_2",
            key="private_goal",
            content="Private AI engineering goal",
        ),
    ]

    for memory in memories:
        store.upsert(memory)

    def embed(texts):
        vectors = []

        for text in texts:
            if "Italian food" in text:
                vectors.append([0.0, 1.0])
            elif "Completed RAG course" in text:
                vectors.append([0.8, 0.6])
            else:
                vectors.append([1.0, 0.0])

        return vectors

    embedding_provider.embed.side_effect = embed

    results = retriever.retrieve(
        user_id="user_1",
        query="Prepare for AI engineering interview",
        k=3,
    )

    context = builder.build(results)

    assert len(results) == 2
    assert context.memory_count == 2

    assert results[0].memory.key == "career_goal"
    assert results[1].memory.key == "rag_course"

    assert "Transition into AI engineering" in (
        context.text
    )

    assert "Completed RAG course" in context.text

    assert "Italian food" not in context.text

    assert "Private AI engineering goal" not in (
        context.text
    )

    assert context.character_count <= 4000

    embedding_provider.embed.assert_called_once()
