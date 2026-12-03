
import asyncio
import os

from pathlib import Path

from anthropic import AsyncAnthropic
from dotenv import load_dotenv

from personal_ai_assistant.memory.llm_memory_extractor import (
    LLMMemoryExtractor,
)
from personal_ai_assistant.memory.memory_candidate_filter import (
    MemoryCandidateFilter,
)
from personal_ai_assistant.memory.memory_extraction_service import (
    MemoryExtractionService,
)
from personal_ai_assistant.memory.sqlite_memory_store import (
    SQLiteMemoryStore,
)


async def main() -> None:
    load_dotenv()

    api_key = os.getenv("ANTHROPIC_API_KEY")

    if not api_key:
        print("Missing ANTHROPIC_API_KEY")
        return

    project_root = Path(__file__).resolve().parents[1]

    store = SQLiteMemoryStore(
        path=project_root / "data" / "memory_demo.db",
    )

    async with AsyncAnthropic(api_key=api_key) as client:

        service = MemoryExtractionService(
            extractor=LLMMemoryExtractor(client=client),
            candidate_filter=MemoryCandidateFilter(),
            store=store,
        )

        messages = [
            {
                "role": "user",
                "content": (
                    "I am an iOS developer. "
                    "My favorite programming language is Swift."
                ),
            },
            {
                "role": "user",
                "content": (
                    "I am learning AI engineering "
                    "to transition into an AI engineer role."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Always use type hints when "
                    "generating Python code for me."
                ),
            },
            {
                "role": "user",
                "content": (
                    "I completed my RAG course last week."
                ),
            },
            {
                "role": "assistant",
                "content": (
                    "You probably prefer Linux."
                ),
            },
            {
                "role": "user",
                "content": "What time is it?",
            },
        ]

        memories = await service.extract_and_store(
            user_id="demo_user",
            conversation_id="demo_conversation",
            messages=messages,
        )

        print(f"\nExtracted memories: {len(memories)}")

        for memory in memories:
            print("\n" + "-" * 50)
            print(f"Type: {memory.memory_type.value}")
            print(f"Key: {memory.key}")
            print(f"Content: {memory.content}")
            print(f"Importance: {memory.importance}")
            print(f"Confidence: {memory.confidence}")
            print(f"Memory ID: {memory.memory_id}")

        print("\n" + "=" * 50)
        print(
            "Persisted memories:",
            store.count("demo_user"),
        )


if __name__ == "__main__":
    asyncio.run(main())
