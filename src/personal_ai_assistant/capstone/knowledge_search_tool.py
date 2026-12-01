
import asyncio
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator

from personal_ai_assistant.rag.retriever import Retriever
from personal_ai_assistant.rag.context_builder import ContextBuilder


class KnowledgeSearchArgs(BaseModel):

    query: str = Field(
        min_length=1,
        max_length=2000,
        description="Search query for the personal knowledge base.",
    )

    k: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Maximum number of document chunks to retrieve.",
    )

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:

        value = value.strip()

        if not value:
            raise ValueError("Query must not be empty")

        return value


class KnowledgeSearchTool:

    def __init__(
        self,
        retriever: Retriever,
        context_builder: ContextBuilder,
    ) -> None:

        self._retriever = retriever
        self._context_builder = context_builder

    async def execute(
        self,
        args: KnowledgeSearchArgs,
    ) -> dict[str, Any]:

        search_id = uuid4().hex

        results = await asyncio.to_thread(
            self._retriever.retrieve,
            args.query,
            args.k,
        )

        context = self._context_builder.build(results)

        if not context.sources:

            return {
                "search_id": search_id,
                "query": args.query,
                "status": "no_results",
                "context": "",
                "sources": [],
                "source_count": 0,
            }

        sources = [
            {
                "source_id": source.source_id,
                "citation": (
                    f"[{search_id}:Source {source.source_id}]"
                ),
                "document": Path(source.source).name,
                "document_id": source.document_id,
                "chunk_id": source.chunk_id,
                "page": source.page,
                "score": source.score,
            }
            for source in context.sources
        ]

        return {
            "search_id": search_id,
            "query": args.query,
            "status": "results_found",
            "context": context.text,
            "sources": sources,
            "source_count": len(sources),
        }
