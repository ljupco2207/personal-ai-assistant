"""Bounded corrective retrieval using the existing scoped RAG components."""
import logging
from dataclasses import dataclass, replace
from time import perf_counter

from personal_ai_assistant.capstone.models import Message
from personal_ai_assistant.rag.adaptive_query_router import AdaptiveQueryRouter
from personal_ai_assistant.rag.context_builder import ContextBuilder, RAGContext
from personal_ai_assistant.rag.evidence_evaluator import (
    EvidenceAssessment, EvidenceEvaluator, EvidenceStatus, insufficient, normalize,
    valid_evidence,
)
from personal_ai_assistant.rag.query_transformation import QueryPlan, QueryStrategy
from personal_ai_assistant.rag.transformed_retriever import TransformedRetriever
from personal_ai_assistant.rag.vector_store import SearchResult

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetrievalAttempt:
    number: int
    strategy: QueryStrategy
    search_count: int
    evidence_count: int
    source_tokens: int
    status: EvidenceStatus
    duration_ms: float
    new_evidence: bool


@dataclass(frozen=True)
class CorrectiveRetrievalResult:
    assessment: EvidenceAssessment
    results: tuple[SearchResult, ...]
    attempts: tuple[RetrievalAttempt, ...]
    stop_reason: str
    context: RAGContext | None = None

    @property
    def is_sufficient(self) -> bool:
        return self.assessment.status == EvidenceStatus.SUFFICIENT and bool(self.results)


class CorrectiveRetriever:
    """Retrieve, evaluate, and search for missing information before abstaining.

    An attempt is one retrieval round, not one vector search. The first round
    can use query fan-out; subsequent rounds use a targeted direct query or
    unused multi-query variants. Only selected source chunks are evaluated
    and returned. Parent expansion can be composed inside TransformedRetriever.
    """

    def __init__(self, router: AdaptiveQueryRouter, retriever: TransformedRetriever,
                 evaluator: EvidenceEvaluator, *, max_corrections: int = 2,
                 candidate_k: int = 10, max_context_tokens: int = 4000,
                 max_context_characters: int = 32000):
        if type(max_corrections) is not int or not 0 <= max_corrections <= 2:
            raise ValueError('Allow zero to two correction rounds')
        for limit in (candidate_k, max_context_tokens, max_context_characters):
            if type(limit) is not int or limit < 1:
                raise ValueError('Retrieval limits must be positive integers')
        if max_context_characters > evaluator.max_source_characters:
            raise ValueError('Evidence character budget exceeds evaluator limit')
        self.router = router
        self.retriever = retriever
        self.evaluator = evaluator
        self.max_corrections = max_corrections
        self.candidate_k = candidate_k
        self.max_context_tokens = max_context_tokens
        self.max_context_characters = max_context_characters

    def _select(self, previous: tuple[SearchResult, ...],
                fresh: tuple[SearchResult, ...], k: int,
                context_builder: ContextBuilder | None = None) -> tuple[SearchResult, ...]:
        # Retain earlier evidence when possible; if the window fills, interleave
        # fresh and previous rank order so corrections have room to contribute.
        # Never compare cosine and fused RRF scores across rounds.
        candidates = valid_evidence((*previous, *fresh))
        combined = (*previous, *fresh)
        if (len(candidates) > k
                or sum(r.chunk.token_count for r in candidates) > self.max_context_tokens
                or sum(len(r.chunk.text) for r in candidates) > self.max_context_characters
                or (context_builder is not None
                    and len(context_builder.build(list(candidates)).sources) != len(candidates))):
            old_ids = {r.chunk.chunk_id for r in previous}
            old_text = {normalize(r.chunk.text) for r in previous}
            new = tuple(r for r in fresh if r.chunk.chunk_id not in old_ids
                        and normalize(r.chunk.text) not in old_text)
            combined = tuple(item for i in range(max(len(previous), len(new)))
                             for group in (new, previous) if i < len(group)
                             for item in (group[i],))
        selected = []
        tokens = characters = 0
        for result in valid_evidence(combined):
            size = len(result.chunk.text)
            count = result.chunk.token_count
            if tokens + count > self.max_context_tokens or characters + size > self.max_context_characters:
                continue
            # Include citation headers and separators in the final context budget.
            if context_builder is not None:
                trial = [*selected, result]
                built = context_builder.build(trial)
                if tuple(s.chunk_id for s in built.sources) != tuple(r.chunk.chunk_id for r in trial):
                    continue
            selected.append(result)
            tokens += count
            characters += size
            if len(selected) == k:
                break
        return tuple(selected)

    @staticmethod
    def _unused_plan(plan: QueryPlan, searched: set[str]) -> QueryPlan | None:
        # DIRECT uses original, not queries; all other strategies use queries.
        if plan.strategy == QueryStrategy.DIRECT:
            key = normalize(plan.original)
            if not key or key in searched:
                return None
            searched.add(key)
            return plan
        queries = []
        for query in plan.queries:
            key = normalize(query)
            if key and key not in searched:
                searched.add(key)
                queries.append(query)
        hypothetical = plan.hypothetical
        if hypothetical is not None:
            key = normalize(hypothetical)
            if not key or key in searched:
                hypothetical = None
            else:
                searched.add(key)
        if not queries and hypothetical is None:
            return None
        return replace(plan, queries=tuple(queries), hypothetical=hypothetical)

    async def retrieve(self, query: str, k: int = 5, *,
                       strategy: QueryStrategy | None = None,
                       history: tuple[Message, ...] = (),
                       context_builder: ContextBuilder | None = None) -> CorrectiveRetrievalResult:
        query = query.strip()
        if not query or len(query) > 4000 or type(k) is not int or not 1 <= k <= self.candidate_k:
            raise ValueError('Invalid corrective retrieval request')
        initial_started = perf_counter()
        decision = await self.router.route(query, strategy=strategy, history=history)
        plan = await self.retriever.transformer.transform(query, decision.strategy, history)
        searched: set[str] = set()
        attempts = []
        evidence: tuple[SearchResult, ...] = ()
        assessment = insufficient('no_usable_evidence')
        stop_reason = 'correction_limit'
        expanded = False

        for number in range(1, self.max_corrections + 2):
            started = initial_started if number == 1 else perf_counter()
            if number > 1:
                # Keep the original intent and use only bounded retrieval text.
                # Each round addresses the combined missing information needs.
                gaps = ' '.join(assessment.missing_information)
                target = f'{query} {gaps}' if gaps else ''
                if target and normalize(target) not in searched:
                    plan = QueryPlan(target, QueryStrategy.DIRECT, (target,))
                elif not expanded:
                    expanded = True
                    plan = await self.retriever.transformer.transform(
                        query, QueryStrategy.MULTI_QUERY, history)
                else:
                    stop_reason = 'no_unused_query'
                    break
            plan = self._unused_plan(plan, searched)
            if plan is None:
                stop_reason = 'no_unused_query'
                break
            search_count = (1 if plan.strategy == QueryStrategy.DIRECT else
                            len(plan.queries) + int(plan.hypothetical is not None))
            try:
                hits = await self.retriever.retrieve_plan(plan, k=self.candidate_k)
            except Exception as exc:
                logger.warning('Corrective retrieval failed: error_type=%s', type(exc).__name__)
                assessment = insufficient('retrieval_failed')
                attempts.append(RetrievalAttempt(number, plan.strategy, search_count,
                                                  0, 0, assessment.status,
                                                  (perf_counter() - started) * 1000, False))
                stop_reason = 'retrieval_failed'
                break
            selected = self._select(evidence, valid_evidence(hits), k, context_builder)
            changed = frozenset((r.chunk.chunk_id, normalize(r.chunk.text)) for r in selected) != frozenset(
                (r.chunk.chunk_id, normalize(r.chunk.text)) for r in evidence)
            evidence = selected
            # Do not pay for or trust a different verdict on unchanged evidence.
            if changed or number == 1:
                assessment = await self.evaluator.evaluate(query, evidence, history=history)
            attempts.append(RetrievalAttempt(number, plan.strategy, search_count,
                                              len(evidence), sum(r.chunk.token_count for r in evidence),
                                              assessment.status, (perf_counter() - started) * 1000,
                                              changed))
            if assessment.status == EvidenceStatus.SUFFICIENT and evidence:
                context = context_builder.build(list(evidence)) if context_builder is not None else None
                if context is not None and tuple(s.chunk_id for s in context.sources) != tuple(
                        r.chunk.chunk_id for r in evidence):
                    return CorrectiveRetrievalResult(insufficient('context_mismatch'), (), tuple(attempts),
                                                     'context_mismatch')
                return CorrectiveRetrievalResult(assessment, evidence, tuple(attempts), 'sufficient', context)
            if assessment.reason in ('evaluation_timeout', 'evaluation_failed', 'evidence_budget_exceeded'):
                stop_reason = assessment.reason
                break
        # Do not pass unverified candidates to answer generation.
        return CorrectiveRetrievalResult(assessment, (), tuple(attempts), stop_reason)
