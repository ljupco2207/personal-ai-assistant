
from unittest.mock import patch

import numpy as np
import pytest

from personal_ai_assistant.rag.local_embedding_provider import (
    LocalEmbeddingProvider,
)


@pytest.fixture
def mock_model():
    with patch(
        "personal_ai_assistant.rag."
        "local_embedding_provider.SentenceTransformer"
    ) as constructor:
        model = constructor.return_value

        model.get_embedding_dimension.return_value = 3

        model.encode.return_value = np.array(
            [[0.6, 0.8, 0.0]],
            dtype=np.float32
        )

        yield constructor, model


def test_model_initialization(mock_model):
    constructor, _ = mock_model

    provider = LocalEmbeddingProvider(
        model_name="test-model",
        device="cpu"
    )

    constructor.assert_called_once_with(
        "test-model",
        device="cpu"
    )

    assert provider.model_id == "test-model"
    assert provider.dimensions == 3


def test_embed_single_text(mock_model):
    _, model = mock_model

    provider = LocalEmbeddingProvider()

    results = provider.embed(["Hello world"])

    assert len(results) == 1
    assert len(results[0]) == 3
    assert results[0] == pytest.approx(
        [0.6, 0.8, 0.0]
    )

    model.encode.assert_called_once_with(
        ["Hello world"],
        batch_size=32,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False
    )


def test_embed_multiple_texts(mock_model):
    _, model = mock_model

    model.encode.return_value = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float32
    )

    provider = LocalEmbeddingProvider()

    results = provider.embed(["First", "Second"])

    assert results == [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ]


def test_empty_input(mock_model):
    _, model = mock_model

    provider = LocalEmbeddingProvider()

    assert provider.embed([]) == []

    model.encode.assert_not_called()


@pytest.mark.parametrize("text", ["", " ", "\n"])
def test_invalid_text(mock_model, text):
    _, model = mock_model

    provider = LocalEmbeddingProvider()

    with pytest.raises(ValueError):
        provider.embed([text])

    model.encode.assert_not_called()


@pytest.mark.parametrize("batch_size", [0, -1])
def test_invalid_batch_size(batch_size):
    with pytest.raises(ValueError):
        LocalEmbeddingProvider(batch_size=batch_size)


def test_unknown_dimensions(mock_model):
    _, model = mock_model

    model.get_embedding_dimension.return_value = None

    with pytest.raises(ValueError):
        LocalEmbeddingProvider()


def test_custom_batch_size(mock_model):
    _, model = mock_model

    provider = LocalEmbeddingProvider(batch_size=16)

    provider.embed(["Hello"])

    assert model.encode.call_args.kwargs["batch_size"] == 16


def test_model_loaded_only_once(mock_model):
    constructor, _ = mock_model

    provider = LocalEmbeddingProvider()

    provider.embed(["First request"])
    provider.embed(["Second request"])

    constructor.assert_called_once()
