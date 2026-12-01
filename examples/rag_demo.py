
import asyncio
import os
from pathlib import Path

from anthropic import AsyncAnthropic
from dotenv import load_dotenv

from personal_ai_assistant.rag.chroma_vector_store import (
    ChromaVectorStore,
)
from personal_ai_assistant.rag.local_embedding_provider import (
    LocalEmbeddingProvider,
)
from personal_ai_assistant.rag.retriever import (
    SemanticRetriever,
)
from personal_ai_assistant.rag.context_builder import (
    ContextBuilder,
)
from personal_ai_assistant.rag.rag_prompt_builder import (
    RAGPromptBuilder,
)
from personal_ai_assistant.rag.rag_service import (
    RAGService,
)


async def main() -> None:
    root = Path(__file__).resolve().parents[1]

    load_dotenv(root / ".env")

    api_key = os.getenv("ANTHROPIC_API_KEY")

    if not api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is missing"
        )

    provider = LocalEmbeddingProvider()

    store = ChromaVectorStore(
        path=root / "data" / "chroma",
        model_id=provider.model_id,
        dimensions=provider.dimensions
    )

    retriever = SemanticRetriever(
        embedding_provider=provider,
        vector_store=store
    )

    async with AsyncAnthropic(api_key=api_key) as client:
        rag = RAGService(
            client=client,
            retriever=retriever,
            context_builder=ContextBuilder(),
            prompt_builder=RAGPromptBuilder()
        )

        print("Personal AI Assistant — RAG Demo")
        print(f"Indexed chunks: {store.count()}")
        print("Type /exit to quit.")

        while True:
            query = await asyncio.to_thread(
                input,
                "\nQuestion: "
            )

            query = query.strip()

            if query.lower() == "/exit":
                break

            if not query:
                continue

            try:
                response = await rag.answer(query, k=3)

                print("\n--- Answer ---")
                print(response.answer)

                print("\n--- Retrieved Sources ---")

                for source in response.sources:
                    print(
                        f"[{source.source_id}] "
                        f"{Path(source.source).name} "
                        f"| Score: {source.score:.4f}"
                    )

                print("\n--- Cited Sources ---")

                for source in response.cited_sources:
                    page = (
                        f", page {source.page}"
                        if source.page is not None
                        else ""
                    )

                    print(
                        f"[{source.source_id}] "
                        f"{Path(source.source).name}"
                        f"{page}"
                    )

                if response.has_invalid_citations:
                    print(
                        "\nWarning: Invalid citations:",
                        response.invalid_citation_ids
                    )

                print("\n--- Token Usage ---")
                print(f"Input: {response.input_tokens}")
                print(f"Output: {response.output_tokens}")
                print(f"Total: {response.total_tokens}")

            except Exception as error:
                print(f"Error: {type(error).__name__}: {error}")


if __name__ == "__main__":
    asyncio.run(main())
