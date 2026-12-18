
from __future__ import annotations

import asyncio
import re
from typing import TYPE_CHECKING

from personal_ai_assistant.capstone.models import Message
from personal_ai_assistant.rag.query_transformation import QueryStrategy
from personal_ai_assistant.rag.transformed_retriever import TransformedRetriever

from personal_ai_assistant.capstone.exceptions import ProviderError
from personal_ai_assistant.rag.corrective_retriever import CorrectiveRetriever

if TYPE_CHECKING:
    from anthropic import AsyncAnthropic

from personal_ai_assistant.rag.retriever import (
    Retriever,
)
from personal_ai_assistant.rag.context_builder import (
    ContextBuilder,
    SourceReference,
)
from personal_ai_assistant.rag.rag_prompt_builder import (
    RAGPromptBuilder,
)
from personal_ai_assistant.rag.rag_response import (
    RAGResponse,
)


class RAGService:

    NO_CONTEXT_ANSWER = (
        "I don't have enough information in the "
        "available documents to answer this question."
    )

    def __init__(
        self,
        client: AsyncAnthropic,
        retriever: Retriever,
        context_builder: ContextBuilder,
        prompt_builder: RAGPromptBuilder,
        model: str = "claude-haiku-4-5",
        max_tokens: int = 1024,
        transformed_retriever: TransformedRetriever | None = None,
        corrective_retriever: CorrectiveRetriever | None = None
    ) -> None:
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")

        self._client = client
        self._retriever = retriever
        self._context_builder = context_builder
        self._prompt_builder = prompt_builder
        self._model = model
        self._max_tokens = max_tokens
        self._transformed_retriever = transformed_retriever
        self._corrective_retriever = corrective_retriever

    async def answer(
        self,
        query: str,
        k: int = 5,
        *,
        strategy: QueryStrategy | None = None,
        history: tuple[Message, ...] = (),
        corrective: bool = False
    ) -> RAGResponse:
        query = query.strip()

        if not query:
            raise ValueError("Query must not be empty")

        if k <= 0:
            raise ValueError("k must be positive")

        diagnostics = {}
        if corrective:
            if self._corrective_retriever is None:
                raise ValueError("Corrective retrieval is not configured")
            retrieval = await self._corrective_retriever.retrieve(
                query, k, strategy=strategy, history=history,
                context_builder=self._context_builder
            )
            diagnostics = {
                "evidence_status": retrieval.assessment.status,
                "retrieval_attempts": retrieval.attempts,
                "retrieval_stop_reason": retrieval.stop_reason,
            }
            if not retrieval.is_sufficient or retrieval.context is None:
                return RAGResponse(self.NO_CONTEXT_ANSWER, (), (), (), **diagnostics)
            context = retrieval.context
        else:
            strategy = QueryStrategy.DIRECT if strategy is None else QueryStrategy(strategy)
            if strategy == QueryStrategy.DIRECT:
                results = await asyncio.to_thread(self._retriever.retrieve, query, k)
            else:
                if self._transformed_retriever is None:
                    raise ValueError("Advanced retrieval is not configured")
                results = await self._transformed_retriever.retrieve(
                    query, k, strategy=strategy, history=history
                )
            context = self._context_builder.build(results)

        if not context.sources:
            return RAGResponse(
                answer=self.NO_CONTEXT_ANSWER,
                sources=(),
                cited_sources=(),
                invalid_citation_ids=(),
                **diagnostics
            )

        prompt = (self._prompt_builder.build(query, context, history=history)
                  if corrective else self._prompt_builder.build(query, context))

        response = await self._client.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            system=prompt.system,
            messages=[
                {
                    "role": "user",
                    "content": prompt.user
                }
            ]
        )

        if corrective and getattr(response, "stop_reason", "end_turn") != "end_turn":
            raise ProviderError("Grounded answer generation did not complete")

        answer = "\n".join(
            block.text
            for block in response.content
            if block.type == "text"
        ).strip()

        if not answer:
            raise RuntimeError(
                "LLM returned an empty answer"
            )

        cited_sources, invalid_ids = self._resolve_citations(
            answer,
            context.sources
        )

        if corrective and (invalid_ids or (not cited_sources and answer != self.NO_CONTEXT_ANSWER)):
            raise ProviderError("Grounded answer requires valid source citations")

        return RAGResponse(
            answer=answer,
            sources=context.sources,
            cited_sources=cited_sources,
            invalid_citation_ids=invalid_ids,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            context_text=context.text,
            **diagnostics
        )

    @staticmethod
    def _resolve_citations(
        answer: str,
        sources: tuple[SourceReference, ...]
    ) -> tuple[
        tuple[SourceReference, ...],
        tuple[int, ...]
    ]:
        source_lookup = {
            source.source_id: source
            for source in sources
        }

        cited_ids = dict.fromkeys(
            int(match)
            for match in re.findall(
                r"\[Source\s+([0-9]{1,9})\]",
                answer,
                flags=re.IGNORECASE
            )
        )

        cited_sources = tuple(
            source_lookup[source_id]
            for source_id in cited_ids
            if source_id in source_lookup
        )

        invalid_ids = tuple(
            source_id
            for source_id in cited_ids
            if source_id not in source_lookup
        )

        return cited_sources, invalid_ids
