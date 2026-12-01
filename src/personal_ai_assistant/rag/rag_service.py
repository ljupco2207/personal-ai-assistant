
import asyncio
import re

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
        max_tokens: int = 1024
    ) -> None:
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")

        self._client = client
        self._retriever = retriever
        self._context_builder = context_builder
        self._prompt_builder = prompt_builder
        self._model = model
        self._max_tokens = max_tokens

    async def answer(
        self,
        query: str,
        k: int = 5
    ) -> RAGResponse:
        query = query.strip()

        if not query:
            raise ValueError("Query must not be empty")

        if k <= 0:
            raise ValueError("k must be positive")

        results = await asyncio.to_thread(
            self._retriever.retrieve,
            query,
            k
        )

        context = self._context_builder.build(results)

        if not context.sources:
            return RAGResponse(
                answer=self.NO_CONTEXT_ANSWER,
                sources=(),
                cited_sources=(),
                invalid_citation_ids=()
            )

        prompt = self._prompt_builder.build(
            query,
            context
        )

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

        return RAGResponse(
            answer=answer,
            sources=context.sources,
            cited_sources=cited_sources,
            invalid_citation_ids=invalid_ids,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            context_text=context.text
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
