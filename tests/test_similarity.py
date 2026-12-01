
import pytest

from personal_ai_assistant.rag.similarity import (
    cosine_similarity,
    rank_documents,
)


def test_identical_vectors():
    assert cosine_similarity(
        [1, 2], [1, 2]
    ) == pytest.approx(1.0)


def test_scaled_vectors():
    assert cosine_similarity(
        [3, 4], [6, 8]
    ) == pytest.approx(1.0)


def test_orthogonal_vectors():
    assert cosine_similarity(
        [1, 0], [0, 1]
    ) == pytest.approx(0.0)


def test_opposite_vectors():
    assert cosine_similarity(
        [1, 0], [-1, 0]
    ) == pytest.approx(-1.0)


@pytest.mark.parametrize(
    "a, b",
    [
        ([], []),
        ([1, 2], [1]),
        ([0, 0], [1, 2]),
        ([1, 2], [0, 0]),
    ],
)
def test_invalid_vectors(a, b):
    with pytest.raises(ValueError):
        cosine_similarity(a, b)


def test_rank_documents():
    documents = {
        "opposite": [-1, 0],
        "identical": [1, 0],
        "orthogonal": [0, 1],
    }

    results = rank_documents([1, 0], documents)

    assert results == [
        ("identical", 1.0),
        ("orthogonal", 0.0),
        ("opposite", -1.0),
    ]


def test_rank_empty_documents():
    assert rank_documents([1, 0], {}) == []
