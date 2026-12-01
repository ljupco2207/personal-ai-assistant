
from unittest.mock import Mock, patch

import pytest

from personal_ai_assistant.rag.document import (
    DocumentChunk,
)
from personal_ai_assistant.rag.vector_store import (
    SearchResult,
)
from personal_ai_assistant.rag.keyword_retriever import (
    KeywordRetriever,
)
from personal_ai_assistant.rag.rank_fusion import (
    ReciprocalRankFusion,
)
from personal_ai_assistant.rag.hybrid_retriever import (
    HybridRetriever,
)
from personal_ai_assistant.rag.cross_encoder_reranker import (
    CrossEncoderReranker,
)
from personal_ai_assistant.rag.reranking_retriever import (
    RerankingRetriever,
)


def make_chunk(
    chunk_id: str,
    text: str
) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        document_id=f"doc-{chunk_id}",
        source=f"{chunk_id}.md",
        text=text,
        chunk_index=0,
        token_count=len(text.split())
    )


def make_result(
    chunk_id: str,
    score: float = 0.5
) -> SearchResult:
    return SearchResult(
        chunk=make_chunk(
            chunk_id,
            f"Content of {chunk_id}"
        ),
        score=score
    )


@pytest.fixture
def chunks() -> list[DocumentChunk]:
    return [
        make_chunk(
            "swift",
            "Swift actors protect mutable state. "
            "Sendable enables safe concurrency."
        ),
        make_chunk(
            "python",
            "Pytest fixtures provide reusable "
            "test dependencies."
        ),
        make_chunk(
            "rag",
            "Embeddings represent semantic meaning."
        ),
        make_chunk(
            "agents",
            "Agents execute tools."
        )
    ]


class TestKeywordRetriever:

    def test_exact_keyword(self, chunks):
        retriever = KeywordRetriever(chunks)

        results = retriever.retrieve("Sendable")

        assert len(results) == 1
        assert results[0].chunk.chunk_id == "swift"

    def test_case_insensitive(self, chunks):
        retriever = KeywordRetriever(chunks)

        results = retriever.retrieve("SENDABLE")

        assert results[0].chunk.chunk_id == "swift"

    def test_multiple_keywords(self, chunks):
        retriever = KeywordRetriever(chunks)

        results = retriever.retrieve(
            "pytest fixtures"
        )

        assert results[0].chunk.chunk_id == "python"

    def test_no_matches(self, chunks):
        retriever = KeywordRetriever(chunks)

        assert retriever.retrieve("Qdrant") == []

    def test_empty_corpus(self):
        retriever = KeywordRetriever([])

        assert retriever.retrieve("Swift") == []

    def test_empty_chunk(self):
        retriever = KeywordRetriever([
            make_chunk("empty", "   ")
        ])

        assert retriever.retrieve("Swift") == []

    def test_punctuation_only_query(self, chunks):
        retriever = KeywordRetriever(chunks)

        assert retriever.retrieve("!!!") == []

    def test_empty_query(self, chunks):
        retriever = KeywordRetriever(chunks)

        with pytest.raises(ValueError):
            retriever.retrieve("   ")

    def test_invalid_k(self, chunks):
        retriever = KeywordRetriever(chunks)

        with pytest.raises(ValueError):
            retriever.retrieve("Swift", k=0)

    def test_top_k(self, chunks):
        retriever = KeywordRetriever(chunks)

        results = retriever.retrieve(
            "Swift pytest embeddings",
            k=2
        )

        assert len(results) == 2


class TestReciprocalRankFusion:

    def test_combines_rankings(self):
        fusion = ReciprocalRankFusion()

        results = fusion.fuse([
            [
                make_result("a"),
                make_result("b")
            ],
            [
                make_result("a"),
                make_result("c")
            ]
        ])

        assert results[0].chunk.chunk_id == "a"
        assert results[0].score == pytest.approx(
            2 / 61
        )

    def test_ignores_original_scores(self):
        fusion = ReciprocalRankFusion()

        results = fusion.fuse([
            [
                make_result("a", 0.1),
                make_result("b", 100.0)
            ]
        ])

        assert results[0].chunk.chunk_id == "a"
        assert results[0].score == pytest.approx(
            1 / 61
        )

    def test_duplicate_in_same_ranking(self):
        fusion = ReciprocalRankFusion()

        results = fusion.fuse([
            [
                make_result("a"),
                make_result("a")
            ]
        ])

        assert len(results) == 1
        assert results[0].score == pytest.approx(
            1 / 61
        )

    def test_empty_rankings(self):
        fusion = ReciprocalRankFusion()

        assert fusion.fuse([[], []]) == []

    def test_single_nonempty_ranking(self):
        fusion = ReciprocalRankFusion()

        results = fusion.fuse([
            [],
            [make_result("a")]
        ])

        assert len(results) == 1
        assert results[0].score == pytest.approx(
            1 / 61
        )

    def test_deterministic_tie_breaking(self):
        fusion = ReciprocalRankFusion()

        results = fusion.fuse([
            [make_result("b")],
            [make_result("a")]
        ])

        assert [
            result.chunk.chunk_id
            for result in results
        ] == ["a", "b"]

    def test_custom_rank_constant(self):
        fusion = ReciprocalRankFusion(
            rank_constant=10
        )

        results = fusion.fuse([
            [make_result("a")]
        ])

        assert results[0].score == pytest.approx(
            1 / 11
        )

    def test_top_k(self):
        fusion = ReciprocalRankFusion()

        results = fusion.fuse([
            [
                make_result("a"),
                make_result("b"),
                make_result("c")
            ]
        ], k=2)

        assert len(results) == 2

    @pytest.mark.parametrize(
        "constant",
        [0, -1, float("nan"), float("inf")]
    )
    def test_invalid_rank_constant(self, constant):
        with pytest.raises(ValueError):
            ReciprocalRankFusion(
                rank_constant=constant
            )

    def test_invalid_k(self):
        fusion = ReciprocalRankFusion()

        with pytest.raises(ValueError):
            fusion.fuse([], k=0)



class TestHybridRetriever:

    @pytest.fixture
    def setup_retriever(self):
        semantic = Mock()
        keyword = Mock()

        semantic.retrieve.return_value = [
            make_result("a"),
            make_result("b")
        ]

        keyword.retrieve.return_value = [
            make_result("a"),
            make_result("c")
        ]

        retriever = HybridRetriever(
            semantic_retriever=semantic,
            keyword_retriever=keyword,
            rank_fusion=ReciprocalRankFusion(),
            candidate_k=20
        )

        return retriever, semantic, keyword

    def test_combines_both_retrievers(
        self, setup_retriever
    ):
        retriever, _, _ = setup_retriever

        results = retriever.retrieve("query", k=3)

        assert len(results) == 3
        assert results[0].chunk.chunk_id == "a"

    def test_candidate_count(self, setup_retriever):
        retriever, semantic, keyword = (
            setup_retriever
        )

        retriever.retrieve("  query  ", k=3)

        semantic.retrieve.assert_called_once_with(
            "query", k=20
        )

        keyword.retrieve.assert_called_once_with(
            "query", k=20
        )

    def test_k_larger_than_candidate_count(
        self, setup_retriever
    ):
        retriever, semantic, keyword = (
            setup_retriever
        )

        retriever.retrieve("query", k=30)

        semantic.retrieve.assert_called_once_with(
            "query", k=30
        )

        keyword.retrieve.assert_called_once_with(
            "query", k=30
        )

    def test_keyword_returns_nothing(
        self, setup_retriever
    ):
        retriever, _, keyword = setup_retriever
        keyword.retrieve.return_value = []

        results = retriever.retrieve("query")

        assert len(results) == 2
        assert results[0].chunk.chunk_id == "a"

    def test_both_return_nothing(
        self, setup_retriever
    ):
        retriever, semantic, keyword = (
            setup_retriever
        )

        semantic.retrieve.return_value = []
        keyword.retrieve.return_value = []

        assert retriever.retrieve("query") == []

    def test_empty_query(self, setup_retriever):
        retriever, semantic, keyword = (
            setup_retriever
        )

        with pytest.raises(ValueError):
            retriever.retrieve(" ")

        semantic.retrieve.assert_not_called()
        keyword.retrieve.assert_not_called()

    def test_invalid_k(self, setup_retriever):
        retriever, _, _ = setup_retriever

        with pytest.raises(ValueError):
            retriever.retrieve("query", k=0)

    def test_invalid_candidate_count(self):
        with pytest.raises(ValueError):
            HybridRetriever(
                semantic_retriever=Mock(),
                keyword_retriever=Mock(),
                rank_fusion=ReciprocalRankFusion(),
                candidate_k=0
            )


class TestCrossEncoderReranker:

    @pytest.fixture
    def setup_reranker(self):
        with patch(
            "personal_ai_assistant.rag."
            "cross_encoder_reranker.CrossEncoder"
        ) as model_class:

            model = model_class.return_value

            reranker = CrossEncoderReranker()

            yield reranker, model

    def test_reranks_by_model_scores(
        self, setup_reranker
    ):
        reranker, model = setup_reranker

        model.predict.return_value = [
            -5.0, 8.0, 2.0
        ]

        results = reranker.rerank(
            "query",
            [
                make_result("a"),
                make_result("b"),
                make_result("c")
            ]
        )

        assert [
            result.chunk.chunk_id
            for result in results
        ] == ["b", "c", "a"]

        assert results[0].score == 8.0

    def test_builds_query_document_pairs(
        self, setup_reranker
    ):
        reranker, model = setup_reranker
        model.predict.return_value = [5.0]

        result = make_result("a")

        reranker.rerank("  query  ", [result])

        args = model.predict.call_args.args

        assert args[0] == [
            ("query", result.chunk.text)
        ]

    def test_preserves_chunk(
        self, setup_reranker
    ):
        reranker, model = setup_reranker
        model.predict.return_value = [5.0]

        original = make_result("a")

        results = reranker.rerank(
            "query", [original]
        )

        assert results[0].chunk is original.chunk

    def test_negative_scores(
        self, setup_reranker
    ):
        reranker, model = setup_reranker
        model.predict.return_value = [-10.0, -3.0]

        results = reranker.rerank(
            "query",
            [make_result("a"), make_result("b")]
        )

        assert results[0].chunk.chunk_id == "b"
        assert results[0].score == -3.0

    def test_top_k(self, setup_reranker):
        reranker, model = setup_reranker
        model.predict.return_value = [1.0, 2.0]

        results = reranker.rerank(
            "query",
            [make_result("a"), make_result("b")],
            k=1
        )

        assert len(results) == 1
        assert results[0].chunk.chunk_id == "b"

    def test_empty_candidates(self, setup_reranker):
        reranker, model = setup_reranker

        assert reranker.rerank("query", []) == []

        model.predict.assert_not_called()

    @pytest.mark.parametrize(
        "score",
        [float("nan"), float("inf"), float("-inf")]
    )
    def test_nonfinite_scores(
        self, setup_reranker, score
    ):
        reranker, model = setup_reranker
        model.predict.return_value = [score]

        with pytest.raises(ValueError):
            reranker.rerank(
                "query", [make_result("a")]
            )

    def test_score_count_mismatch(
        self, setup_reranker
    ):
        reranker, model = setup_reranker
        model.predict.return_value = []

        with pytest.raises(ValueError):
            reranker.rerank(
                "query", [make_result("a")]
            )

    def test_empty_query(self, setup_reranker):
        reranker, _ = setup_reranker

        with pytest.raises(ValueError):
            reranker.rerank(" ", [])

    def test_invalid_k(self, setup_reranker):
        reranker, _ = setup_reranker

        with pytest.raises(ValueError):
            reranker.rerank("query", [], k=0)

    def test_invalid_batch_size(self):
        with pytest.raises(ValueError):
            CrossEncoderReranker(batch_size=0)


class TestRerankingRetriever:

    @pytest.fixture
    def setup_retriever(self):
        retriever = Mock()
        reranker = Mock()

        retriever.retrieve.return_value = [
            make_result("a"),
            make_result("b")
        ]

        reranker.rerank.return_value = [
            make_result("b", 5.0),
            make_result("a", -8.0)
        ]

        return retriever, reranker

    def test_retrieval_and_reranking(
        self, setup_retriever
    ):
        base, reranker = setup_retriever

        retriever = RerankingRetriever(
            retriever=base,
            reranker=reranker,
            candidate_k=20
        )

        results = retriever.retrieve(
            "  query  ", k=2
        )

        base.retrieve.assert_called_once_with(
            "query", k=20
        )

        reranker.rerank.assert_called_once_with(
            query="query",
            results=base.retrieve.return_value,
            k=2
        )

        assert results[0].chunk.chunk_id == "b"

    def test_relevance_filter(
        self, setup_retriever
    ):
        base, reranker = setup_retriever

        retriever = RerankingRetriever(
            retriever=base,
            reranker=reranker,
            min_score=0.0
        )

        results = retriever.retrieve("query")

        assert len(results) == 1
        assert results[0].score == 5.0

    def test_threshold_is_inclusive(
        self, setup_retriever
    ):
        base, reranker = setup_retriever

        retriever = RerankingRetriever(
            retriever=base,
            reranker=reranker,
            min_score=5.0
        )

        results = retriever.retrieve("query")

        assert len(results) == 1
        assert results[0].score == 5.0

    def test_all_results_filtered(
        self, setup_retriever
    ):
        base, reranker = setup_retriever

        retriever = RerankingRetriever(
            retriever=base,
            reranker=reranker,
            min_score=10.0
        )

        assert retriever.retrieve("query") == []

    def test_no_threshold(
        self, setup_retriever
    ):
        base, reranker = setup_retriever

        retriever = RerankingRetriever(
            retriever=base,
            reranker=reranker
        )

        results = retriever.retrieve("query")

        assert len(results) == 2

    def test_no_candidates(
        self, setup_retriever
    ):
        base, reranker = setup_retriever
        base.retrieve.return_value = []

        retriever = RerankingRetriever(
            retriever=base,
            reranker=reranker
        )

        assert retriever.retrieve("query") == []

        reranker.rerank.assert_not_called()

    def test_empty_query(self, setup_retriever):
        base, reranker = setup_retriever

        retriever = RerankingRetriever(
            retriever=base,
            reranker=reranker
        )

        with pytest.raises(ValueError):
            retriever.retrieve(" ")

        base.retrieve.assert_not_called()

    def test_invalid_k(self, setup_retriever):
        base, reranker = setup_retriever

        retriever = RerankingRetriever(
            retriever=base,
            reranker=reranker
        )

        with pytest.raises(ValueError):
            retriever.retrieve("query", k=0)

    def test_invalid_candidate_count(self):
        with pytest.raises(ValueError):
            RerankingRetriever(
                retriever=Mock(),
                reranker=Mock(),
                candidate_k=0
            )

    @pytest.mark.parametrize(
        "score",
        [float("nan"), float("inf"), float("-inf")]
    )
    def test_invalid_min_score(self, score):
        with pytest.raises(ValueError):
            RerankingRetriever(
                retriever=Mock(),
                reranker=Mock(),
                min_score=score
            )

    def test_retrieval_failure(self):
        base = Mock()
        reranker = Mock()

        base.retrieve.side_effect = RuntimeError(
            "Retrieval failed"
        )

        retriever = RerankingRetriever(
            retriever=base,
            reranker=reranker
        )

        with pytest.raises(RuntimeError):
            retriever.retrieve("query")

        reranker.rerank.assert_not_called()
