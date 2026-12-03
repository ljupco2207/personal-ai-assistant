
import json

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from anthropic.types import TextBlock
from pydantic import ValidationError

from personal_ai_assistant.memory.memory_candidate import (
    MemoryCandidate,
    MemoryExtractionResult,
)
from personal_ai_assistant.memory.memory_candidate_filter import (
    MemoryCandidateFilter,
)
from personal_ai_assistant.memory.llm_memory_extractor import (
    LLMMemoryExtractor,
    MemoryExtractionError,
)
from personal_ai_assistant.memory.memory_extraction_service import (
    MemoryExtractionService,
)
from personal_ai_assistant.memory.memory_record import (
    MemoryRecord,
)
from personal_ai_assistant.memory.memory_type import (
    MemoryType,
)
from personal_ai_assistant.memory.sqlite_memory_store import (
    SQLiteMemoryStore,
)


# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------


def make_candidate(**overrides):
    data = {
        "memory_type": MemoryType.SEMANTIC,
        "key": "profession",
        "content": "iOS developer",
        "evidence": "I am an iOS developer",
        "importance": 0.9,
        "confidence": 1.0,
    }

    data.update(overrides)

    return MemoryCandidate(**data)


def make_memory(**overrides):
    data = {
        "user_id": "user_1",
        "memory_type": MemoryType.SEMANTIC,
        "key": "profession",
        "content": "iOS developer",
        "importance": 0.9,
        "confidence": 1.0,
    }

    data.update(overrides)

    return MemoryRecord(**data)


def make_response(
    text: str,
    stop_reason: str = "end_turn",
):
    return SimpleNamespace(
        stop_reason=stop_reason,
        content=[
            TextBlock(
                type="text",
                text=text,
            )
        ],
    )


# ---------------------------------------------------------
# Fixtures
# ---------------------------------------------------------


@pytest.fixture
def candidate():
    return make_candidate()


@pytest.fixture
def candidate_filter():
    return MemoryCandidateFilter()


@pytest.fixture
def client():
    client = MagicMock()

    client.messages.create = AsyncMock(
        return_value=make_response(
            json.dumps({"candidates": []})
        )
    )

    return client


@pytest.fixture
def extractor(client):
    return LLMMemoryExtractor(client=client)


@pytest.fixture
def store(tmp_path):
    return SQLiteMemoryStore(
        path=tmp_path / "assistant.db",
    )


@pytest.fixture
def mock_extractor(candidate):
    extractor = MagicMock()

    extractor.extract = AsyncMock(
        return_value=[candidate]
    )

    return extractor


@pytest.fixture
def service(
    mock_extractor,
    candidate_filter,
    store,
):
    return MemoryExtractionService(
        extractor=mock_extractor,
        candidate_filter=candidate_filter,
        store=store,
    )


# ---------------------------------------------------------
# 1. Memory candidate validation
# ---------------------------------------------------------


def test_valid_memory_candidate(candidate):
    assert candidate.memory_type == MemoryType.SEMANTIC
    assert candidate.key == "profession"
    assert candidate.content == "iOS developer"
    assert candidate.importance == 0.9
    assert candidate.confidence == 1.0


@pytest.mark.parametrize(
    "overrides",
    [
        {"key": "Invalid Key"},
        {"content": "   "},
        {"evidence": ""},
        {"importance": 1.5},
        {"confidence": -0.1},
        {"memory_type": "unknown"},
    ],
)
def test_invalid_memory_candidate(overrides):
    with pytest.raises(ValidationError):
        make_candidate(**overrides)


def test_extraction_result_rejects_too_many_candidates(
    candidate,
):
    with pytest.raises(ValidationError):
        MemoryExtractionResult(
            candidates=[candidate] * 11
        )


# ---------------------------------------------------------
# 2. LLM memory extraction
# ---------------------------------------------------------


@pytest.mark.asyncio
async def test_extractor_returns_valid_candidates(
    client,
    extractor,
    candidate,
):
    result = MemoryExtractionResult(
        candidates=[candidate]
    )

    client.messages.create.return_value = make_response(
        result.model_dump_json()
    )

    candidates = await extractor.extract(
        ["I am an iOS developer"]
    )

    assert candidates == [candidate]

    client.messages.create.assert_awaited_once()


@pytest.mark.asyncio
async def test_extractor_sends_schema_and_user_messages(
    client,
    extractor,
):
    await extractor.extract(
        ["I prefer Swift."]
    )

    request = client.messages.create.call_args.kwargs

    assert "JSON schema:" in request["system"]
    assert request["model"] == "claude-haiku-4-5"
    assert request["max_tokens"] == 2048

    payload = json.loads(
        request["messages"][0]["content"]
    )

    assert payload == {
        "user_messages": ["I prefer Swift."]
    }

    assert "tools" not in request


@pytest.mark.asyncio
async def test_extractor_skips_empty_input(
    client,
    extractor,
):
    result = await extractor.extract(
        ["", "   "]
    )

    assert result == []

    client.messages.create.assert_not_awaited()


@pytest.mark.asyncio
async def test_extractor_returns_empty_candidates(
    extractor,
):
    result = await extractor.extract(
        ["Hello, how are you?"]
    )

    assert result == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response_text",
    [
        "This is not JSON",
        '{"candidates": [{"key": "profession"}]}',
        "",
    ],
)
async def test_extractor_rejects_invalid_response(
    client,
    extractor,
    response_text,
):
    client.messages.create.return_value = make_response(
        response_text
    )

    with pytest.raises(MemoryExtractionError):
        await extractor.extract(
            ["I am an iOS developer"]
        )


@pytest.mark.asyncio
async def test_extractor_rejects_truncated_response(
    client,
    extractor,
):
    client.messages.create.return_value = make_response(
        '{"candidates": []}',
        stop_reason="max_tokens",
    )

    with pytest.raises(
        MemoryExtractionError,
        match="did not complete",
    ):
        await extractor.extract(
            ["I am an iOS developer"]
        )


@pytest.mark.asyncio
async def test_extractor_rejects_oversized_input(
    client,
):
    extractor = LLMMemoryExtractor(
        client=client,
        max_input_characters=100,
    )

    with pytest.raises(
        MemoryExtractionError,
        match="too large",
    ):
        await extractor.extract(
            ["x" * 1000]
        )

    client.messages.create.assert_not_awaited()


# ---------------------------------------------------------
# 3. Memory candidate filtering
# ---------------------------------------------------------


def test_filter_accepts_supported_candidate(
    candidate_filter,
    candidate,
):
    result = candidate_filter.filter(
        candidates=[candidate],
        user_messages=[
            "I am an iOS developer."
        ],
    )

    assert result == [candidate]


@pytest.mark.parametrize(
    "overrides",
    [
        {"importance": 0.2},
        {"confidence": 0.5},
        {"evidence": "I am a Python developer"},
    ],
)
def test_filter_rejects_unsupported_candidates(
    candidate_filter,
    overrides,
):
    candidate = make_candidate(**overrides)

    result = candidate_filter.filter(
        candidates=[candidate],
        user_messages=[
            "I am an iOS developer."
        ],
    )

    assert result == []


@pytest.mark.parametrize(
    "secret",
    [
        "sk-example1234567890",
        "password: example-password",
        "api_key=example-secret",
    ],
)
def test_filter_rejects_sensitive_data(
    candidate_filter,
    secret,
):
    candidate = make_candidate(
        key="credential",
        content=secret,
        evidence=secret,
    )

    result = candidate_filter.filter(
        candidates=[candidate],
        user_messages=[secret],
    )

    assert result == []


def test_filter_removes_duplicate_candidates(
    candidate_filter,
    candidate,
):
    duplicate = make_candidate(
        content="IOS DEVELOPER"
    )

    result = candidate_filter.filter(
        candidates=[
            candidate,
            candidate,
            duplicate,
        ],
        user_messages=[
            "I am an iOS developer"
        ],
    )

    assert result == [candidate]


# ---------------------------------------------------------
# 4. SQLite memory storage
# ---------------------------------------------------------


def test_store_saves_and_loads_memory(store):
    memory = make_memory()

    store.upsert(memory)

    loaded = store.get(
        user_id=memory.user_id,
        memory_id=memory.memory_id,
    )

    assert loaded == memory


def test_store_persists_after_restart(tmp_path):
    path = tmp_path / "assistant.db"

    first_store = SQLiteMemoryStore(path=path)

    memory = make_memory()

    first_store.upsert(memory)

    second_store = SQLiteMemoryStore(path=path)

    loaded = second_store.get(
        user_id=memory.user_id,
        memory_id=memory.memory_id,
    )

    assert loaded == memory


def test_store_updates_existing_memory(store):
    memory = make_memory()

    store.upsert(memory)

    updated = replace(
        memory,
        content="Senior iOS developer",
        updated_at=(
            memory.updated_at
            + timedelta(seconds=1)
        ),
    )

    store.upsert(updated)

    loaded = store.get(
        user_id=memory.user_id,
        memory_id=memory.memory_id,
    )

    assert loaded == updated

    assert store.count(
        user_id=memory.user_id
    ) == 1


def test_store_isolates_users(store):
    first = make_memory(
        user_id="user_1",
    )

    second = make_memory(
        user_id="user_2",
        memory_id=first.memory_id,
        content="Python developer",
    )

    store.upsert(first)
    store.upsert(second)

    assert store.get(
        "user_1",
        first.memory_id,
    ) == first

    assert store.get(
        "user_2",
        first.memory_id,
    ) == second

    assert store.list_memories(
        "user_1"
    ) == [first]

    assert store.list_memories(
        "user_2"
    ) == [second]


def test_store_filters_by_memory_type(store):
    semantic = make_memory(
        memory_type=MemoryType.SEMANTIC,
    )

    procedural = make_memory(
        memory_type=MemoryType.PROCEDURAL,
        key="coding_style",
        content="Always use type hints",
    )

    store.upsert(semantic)
    store.upsert(procedural)

    result = store.list_memories(
        user_id="user_1",
        memory_type=MemoryType.PROCEDURAL,
    )

    assert result == [procedural]


def test_store_excludes_expired_and_inactive_memories(
    store,
):
    now = datetime.now(timezone.utc)

    active = make_memory()

    expired = make_memory(
        created_at=now - timedelta(days=2),
        updated_at=now - timedelta(days=2),
        expires_at=now - timedelta(days=1),
    )

    inactive = make_memory(
        is_active=False,
    )

    store.upsert(active)
    store.upsert(expired)
    store.upsert(inactive)

    assert store.list_memories(
        user_id="user_1",
    ) == [active]

    assert store.count(
        user_id="user_1",
        active_only=False,
    ) == 3


def test_store_deletes_memory(store):
    memory = make_memory()

    store.upsert(memory)

    assert store.delete(
        memory.user_id,
        memory.memory_id,
    ) is True

    assert store.get(
        memory.user_id,
        memory.memory_id,
    ) is None

    assert store.delete(
        memory.user_id,
        memory.memory_id,
    ) is False


def test_store_prevents_cross_user_deletion(store):
    memory = make_memory(
        user_id="user_1"
    )

    store.upsert(memory)

    assert store.delete(
        "user_2",
        memory.memory_id,
    ) is False

    assert store.get(
        "user_1",
        memory.memory_id,
    ) == memory


# ---------------------------------------------------------
# 5. Memory extraction service integration
# ---------------------------------------------------------


@pytest.mark.asyncio
async def test_service_extracts_and_persists_memory(
    service,
    store,
):
    result = await service.extract_and_store(
        user_id="user_1",
        conversation_id="conversation_1",
        messages=[
            {
                "role": "user",
                "content": "I am an iOS developer",
            }
        ],
    )

    assert len(result) == 1

    memory = result[0]

    assert memory.user_id == "user_1"
    assert memory.source_conversation_id == (
        "conversation_1"
    )
    assert memory.key == "profession"
    assert memory.content == "iOS developer"

    assert store.get(
        memory.user_id,
        memory.memory_id,
    ) == memory


@pytest.mark.asyncio
async def test_service_ignores_assistant_and_tool_messages(
    service,
    mock_extractor,
):
    messages = [
        {
            "role": "user",
            "content": "I am an iOS developer",
        },
        {
            "role": "assistant",
            "content": "You probably prefer Kotlin.",
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "tool_1",
                    "content": "Untrusted tool information",
                }
            ],
        },
    ]

    await service.extract_and_store(
        user_id="user_1",
        conversation_id="conversation_1",
        messages=messages,
    )

    mock_extractor.extract.assert_awaited_once_with(
        user_messages=[
            "I am an iOS developer"
        ]
    )


@pytest.mark.asyncio
async def test_service_skips_empty_conversation(
    service,
    mock_extractor,
    store,
):
    result = await service.extract_and_store(
        user_id="user_1",
        conversation_id="conversation_1",
        messages=[],
    )

    assert result == []

    mock_extractor.extract.assert_not_awaited()

    assert store.count("user_1") == 0


@pytest.mark.asyncio
async def test_service_does_not_store_rejected_candidates(
    service,
    mock_extractor,
    store,
):
    mock_extractor.extract.return_value = [
        make_candidate(
            evidence="I prefer Python"
        )
    ]

    result = await service.extract_and_store(
        user_id="user_1",
        conversation_id="conversation_1",
        messages=[
            {
                "role": "user",
                "content": "I am an iOS developer",
            }
        ],
    )

    assert result == []
    assert store.count("user_1") == 0


@pytest.mark.asyncio
async def test_service_does_not_store_on_extraction_failure(
    service,
    mock_extractor,
    store,
):
    mock_extractor.extract.side_effect = (
        MemoryExtractionError(
            "Extraction failed"
        )
    )

    with pytest.raises(MemoryExtractionError):
        await service.extract_and_store(
            user_id="user_1",
            conversation_id="conversation_1",
            messages=[
                {
                    "role": "user",
                    "content": "I am an iOS developer",
                }
            ],
        )

    assert store.count("user_1") == 0


@pytest.mark.asyncio
async def test_complete_memory_extraction_pipeline(
    client,
    extractor,
    candidate_filter,
    store,
):
    candidates = [
        make_candidate(),
        make_candidate(
            key="preferred_language",
            content="Swift",
            evidence="I prefer Swift",
        ),
        make_candidate(
            key="preferred_os",
            content="Linux",
            evidence="I prefer Linux",
        ),
    ]

    response = MemoryExtractionResult(
        candidates=candidates,
    )

    client.messages.create.return_value = make_response(
        response.model_dump_json()
    )

    service = MemoryExtractionService(
        extractor=extractor,
        candidate_filter=candidate_filter,
        store=store,
    )

    result = await service.extract_and_store(
        user_id="user_1",
        conversation_id="conversation_1",
        messages=[
            {
                "role": "user",
                "content": "I am an iOS developer",
            },
            {
                "role": "user",
                "content": "I prefer Swift",
            },
        ],
    )

    assert len(result) == 2

    memories = store.list_memories("user_1")

    assert len(memories) == 2

    assert {
        memory.key: memory.content
        for memory in memories
    } == {
        "profession": "iOS developer",
        "preferred_language": "Swift",
    }

    assert all(
        memory.source_conversation_id
        == "conversation_1"
        for memory in memories
    )

    assert store.count("user_2") == 0

    client.messages.create.assert_awaited_once()
