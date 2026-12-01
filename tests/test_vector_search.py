
import pytest

from personal_ai_assistant.rag.vector_search import VectorSearch


@pytest.fixture
def engine() -> VectorSearch:
    return VectorSearch({
        "A": [1, 0],
        "B": [0, 1],
        "C": [-1, 0],
    })


def test_search_ranking(engine):
    results = engine.search([1, 0], k=3)

    assert [name for name, _ in results] == [
        "A", "B", "C"
    ]

    assert [score for _, score in results] == pytest.approx(
        [1.0, 0.0, -1.0]
    )


def test_top_k(engine):
    results = engine.search([1, 0], k=2)

    assert len(results) == 2
    assert results[0][0] == "A"
    assert results[1][0] == "B"


def test_k_larger_than_document_count(engine):
    assert len(engine.search([1, 0], k=10)) == 3


def test_query_normalization(engine):
    assert engine.search([1, 0]) == engine.search([10, 0])


def test_document_normalization():
    engine = VectorSearch({
        "A": [3, 4],
        "B": [6, 8],
    })

    results = engine.search([3, 4], k=2)

    assert [score for _, score in results] == pytest.approx(
        [1.0, 1.0]
    )


@pytest.mark.parametrize(
    "documents",
    [
        {},
        {"A": []},
        {"A": [0, 0]},
        {"A": [1, 2], "B": [1]},
        {"A": [float("nan"), 1]},
        {"A": [float("inf"), 1]},
    ],
)
def test_invalid_documents(documents):
    with pytest.raises(ValueError):
        VectorSearch(documents)


@pytest.mark.parametrize(
    "query",
    [
        [],
        [1],
        [1, 2, 3],
        [0, 0],
        [float("nan"), 1],
        [float("inf"), 1],
    ],
)
def test_invalid_query(engine, query):
    with pytest.raises(ValueError):
        engine.search(query)


@pytest.mark.parametrize("k", [0, -1])
def test_invalid_k(engine, k):
    with pytest.raises(ValueError):
        engine.search([1, 0], k=k)
