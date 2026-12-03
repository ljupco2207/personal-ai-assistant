
import asyncio
import logging
import math
import os

from pathlib import Path
from time import perf_counter

from anthropic import AsyncAnthropic
from dotenv import load_dotenv

from personal_ai_assistant.capstone.agent import (
    Agent,
    AgentTimeoutError,
    AgentMaxStepsError,
)
from personal_ai_assistant.capstone.agent_response_truncated_error import (
    AgentResponseTruncatedError,
)
from personal_ai_assistant.capstone.app_setup import build_agent
from personal_ai_assistant.capstone.conversation import Conversation
from personal_ai_assistant.capstone.logging_config import configure_logging
from personal_ai_assistant.capstone.observability import log_event
from personal_ai_assistant.memory.persistent_conversation_manager import (
    PersistentConversationManager,
)
from personal_ai_assistant.memory.sqlite_conversation_store import (
    SQLiteConversationStore,
)
from personal_ai_assistant.memory.memory_manager import MemoryManager
from personal_ai_assistant.memory.memory_setup import build_memory_manager
from personal_ai_assistant.memory.memory_type import MemoryType


def print_help() -> None:
    print("""
Available commands:

Conversation management:
/help               Show available commands
/history            Show conversation history
/stats              Show conversation statistics
/new                Start a new conversation
/clear              Start a new conversation
/conversations      List saved conversations
/resume <id>        Resume a saved conversation

Memory management:
/memories           Show active memories
/memories all       Show all stored memories
/memory-stats       Show memory statistics
/forget <id>        Delete a memory record
/deactivate <id>    Deactivate a memory
/memory on          Enable automatic learning
/memory off         Disable automatic learning

General:
/exit               Exit the assistant

Conversations are automatically saved after successful interactions.
Automatic learning extracts reusable information from successful turns.
Learning uses the configured cloud LLM.
Disabling learning does not disable retrieval of existing memories.
Deleting a memory does not delete its original conversation or summary.

Enter any other text to talk to the AI Agent.
""")


def print_history(
    conversation: Conversation,
) -> None:

    if not conversation.messages:
        print("Conversation is empty.")
        return

    for message in conversation.messages:

        role = message["role"]
        content = message["content"]

        if isinstance(content, str):
            print(f"{role.capitalize()}: {content}")

        elif role == "assistant":

            for block in content:

                if isinstance(block, dict):

                    if block.get("type") == "text":
                        print(
                            f"Assistant: {block['text']}"
                        )

                elif getattr(block, "type", None) == "text":
                    print(f"Assistant: {block.text}")


def print_stats(
    conversation: Conversation,
) -> None:

    user_messages = sum(
        1
        for message in conversation.messages
        if message["role"] == "user"
        and isinstance(message["content"], str)
    )

    print(f"Conversation ID: {conversation.id}")
    print(f"User messages: {user_messages}")
    print(
        f"Total API messages: "
        f"{len(conversation.messages)}"
    )


async def print_conversations(
    manager: PersistentConversationManager,
) -> None:

    records = await asyncio.to_thread(
        manager.list_conversations
    )

    if not records:
        print("No saved conversations.")
        return

    print("\nSaved conversations:\n")

    for record in records:

        print(f"ID: {record.conversation_id}")
        print(f"Title: {record.title}")
        print(
            f"Updated: "
            f"{record.updated_at.astimezone():%Y-%m-%d %H:%M:%S}\n"
        )


async def print_memories(
    manager: MemoryManager,
    active_only: bool = True,
) -> None:

    memories = await manager.list_memories(
        active_only=active_only,
    )

    if not memories:
        print("No memories found.")
        return

    print(f"\nStored memories: {len(memories)}\n")

    for index, memory in enumerate(
        memories,
        start=1,
    ):

        if memory.is_expired():
            status = "expired"
        elif not memory.is_active:
            status = "inactive"
        else:
            status = "active"

        print(f"{index}. [{memory.memory_type.value}]")
        print(f"   ID: {memory.memory_id}")
        print(f"   Key: {memory.key}")
        print(f"   Content: {memory.content}")
        print(f"   Importance: {memory.importance:.2f}")
        print(f"   Confidence: {memory.confidence:.2f}")
        print(f"   Status: {status}")
        print(
            f"   Updated: "
            f"{memory.updated_at.astimezone():%Y-%m-%d %H:%M:%S}"
        )
        print()


async def print_memory_stats(
    manager: MemoryManager,
    learning_enabled: bool,
) -> None:

    memories = await manager.list_memories(
        active_only=False,
    )

    active_memories = [
        memory
        for memory in memories
        if memory.is_available()
    ]

    expired_memories = [
        memory
        for memory in memories
        if memory.is_expired()
    ]

    inactive_memories = [
        memory
        for memory in memories
        if not memory.is_active
    ]

    print("\nMemory statistics:")
    print(f"User ID: {manager.user_id}")
    print(f"Total memories: {len(memories)}")
    print(f"Available memories: {len(active_memories)}")
    print(f"Inactive memories: {len(inactive_memories)}")
    print(f"Expired memories: {len(expired_memories)}")

    print("\nAvailable memories by type:")

    for memory_type in MemoryType:

        count = sum(
            1
            for memory in active_memories
            if memory.memory_type == memory_type
        )

        print(f"  {memory_type.value}: {count}")

    print(
        "\nAutomatic learning: "
        f"{'enabled' if learning_enabled else 'disabled'}"
    )
    print()


async def learn_from_turn(
    memory_manager: MemoryManager,
    conversation_id: str,
    user_message: str,
    timeout_seconds: float = 15.0,
) -> None:

    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not math.isfinite(timeout_seconds)
        or timeout_seconds <= 0
    ):
        raise ValueError(
            "timeout_seconds must be a positive finite number"
        )

    started_at = perf_counter()

    log_event("memory_learning_started")

    try:

        async with asyncio.timeout(timeout_seconds):

            stored_memories = await memory_manager.learn(
                conversation_id=conversation_id,
                messages=[
                    {
                        "role": "user",
                        "content": user_message,
                    }
                ],
            )

        log_event(
            "memory_learning_completed",
            stored_memory_count=len(stored_memories),
            duration_ms=round(
                (perf_counter() - started_at) * 1000,
                2,
            ),
        )

    except Exception as error:

        log_event(
            "memory_learning_failed",
            level=logging.WARNING,
            error_code=type(error).__name__,
            duration_ms=round(
                (perf_counter() - started_at) * 1000,
                2,
            ),
        )

        print(
            "Warning: Automatic memory learning "
            "could not complete."
        )


async def handle_memory_command(
    user_input: str,
    memory_manager: MemoryManager,
    learning_enabled: bool,
) -> tuple[bool, bool]:

    parts = user_input.split(maxsplit=1)

    command = parts[0].lower()

    argument = (
        parts[1].strip()
        if len(parts) > 1
        else ""
    )

    memory_commands = {
        "/memories",
        "/memory-stats",
        "/forget",
        "/deactivate",
        "/memory",
    }

    if command not in memory_commands:
        return False, learning_enabled

    try:

        match command:

            case "/memories":

                if argument.lower() not in {"", "all"}:
                    print("Usage: /memories [all]")
                    return True, learning_enabled

                await print_memories(
                    manager=memory_manager,
                    active_only=(
                        argument.lower() != "all"
                    ),
                )

            case "/memory-stats":

                if argument:
                    print("Usage: /memory-stats")
                    return True, learning_enabled

                await print_memory_stats(
                    manager=memory_manager,
                    learning_enabled=learning_enabled,
                )

            case "/forget":

                if not argument:
                    print("Usage: /forget <memory_id>")
                    return True, learning_enabled

                result = await memory_manager.delete_memory(
                    memory_id=argument,
                )

                print(result.reason)

                if result.changed:

                    log_event(
                        "memory_deleted",
                        memory_operation=result.operation.value,
                    )

                    print(
                        "The original conversation and "
                        "summary have not been deleted."
                    )

            case "/deactivate":

                if not argument:
                    print("Usage: /deactivate <memory_id>")
                    return True, learning_enabled

                result = (
                    await memory_manager.deactivate_memory(
                        memory_id=argument,
                    )
                )

                print(result.reason)

                if result.changed:

                    log_event(
                        "memory_deactivated",
                        memory_operation=result.operation.value,
                    )

            case "/memory":

                match argument.lower():

                    case "on":
                        learning_enabled = True
                        print("Automatic learning enabled.")

                    case "off":
                        learning_enabled = False
                        print("Automatic learning disabled.")

                    case _:
                        print("Usage: /memory on|off")

    except Exception as error:

        log_event(
            "memory_command_failed",
            level=logging.WARNING,
            error_code=type(error).__name__,
        )

        print(
            f"Memory operation failed: "
            f"{type(error).__name__}"
        )

    return True, learning_enabled


async def run_cli(
    agent: Agent,
    conversation_manager: PersistentConversationManager,
    memory_manager: MemoryManager | None = None,
    learning_enabled: bool = True,
    memory_learning_timeout_seconds: float = 15.0,
) -> None:

    if memory_manager is not agent.memory_manager:
        raise ValueError(
            "Agent and CLI must share the same memory manager"
        )

    if (
        memory_manager is not None
        and memory_manager.user_id
        != conversation_manager.user_id
    ):
        raise ValueError(
            "Conversation and memory user identity mismatch"
        )

    if (
        isinstance(memory_learning_timeout_seconds, bool)
        or not isinstance(
            memory_learning_timeout_seconds,
            (int, float),
        )
        or not math.isfinite(memory_learning_timeout_seconds)
        or memory_learning_timeout_seconds <= 0
    ):
        raise ValueError(
            "Memory learning timeout must be positive and finite"
        )

    conversation = conversation_manager.create()

    print("\nPersonal AI Assistant")
    print("Type /help for available commands.")

    if memory_manager is not None:

        print("Long-term memory: enabled")
        print(
            "Automatic learning: "
            f"{'enabled' if learning_enabled else 'disabled'}"
        )

        if learning_enabled:
            print(
                "Reusable information may be extracted "
                "and stored using the cloud LLM."
            )
            print("Use /memory off to disable learning.")

    else:
        print("Long-term memory: disabled")

    print()

    while True:

        try:

            user_input = (
                await asyncio.to_thread(
                    input,
                    "You: ",
                )
            ).strip()

        except (EOFError, KeyboardInterrupt):
            break

        if not user_input:
            continue

        command = user_input.lower()

        match command:

            case "/exit" | "exit":
                break

            case "/help":
                print_help()
                continue

            case "/history":
                print_history(conversation)
                continue

            case "/stats":
                print_stats(conversation)
                continue

            case "/clear" | "/new":
                conversation = conversation_manager.create()
                print("New conversation started.")
                continue

            case "/conversations":

                try:
                    await print_conversations(
                        conversation_manager
                    )

                except Exception as error:
                    print(
                        "Could not list conversations: "
                        f"{type(error).__name__}"
                    )

                continue

            case "/resume":
                print("Usage: /resume <conversation_id>")
                continue

        if command.startswith("/resume "):

            conversation_id = (
                user_input.split(maxsplit=1)[1].strip()
            )

            try:

                restored = await asyncio.to_thread(
                    conversation_manager.resume,
                    conversation_id,
                )

                if restored is None:
                    print("Conversation not found.")

                else:

                    conversation = restored

                    print("Conversation restored.")
                    print(
                        f"Conversation ID: {conversation.id}"
                    )
                    print(
                        f"Loaded messages: "
                        f"{len(conversation.messages)}"
                    )

            except Exception as error:

                print(
                    "Could not restore conversation: "
                    f"{type(error).__name__}"
                )

            continue

        # Memory commands are local operations.
        # They must not be sent to the Agent.
        if memory_manager is not None:

            handled, learning_enabled = (
                await handle_memory_command(
                    user_input=user_input,
                    memory_manager=memory_manager,
                    learning_enabled=learning_enabled,
                )
            )

            if handled:
                continue

        # Prevent unknown commands from reaching the LLM.
        if command.startswith("/"):

            print(
                "Unknown or unavailable command. "
                "Type /help."
            )

            continue

        # Generate the assistant response.
        try:

            response = await agent.run(
                user_message=user_input,
                conversation=conversation,
            )

        except AgentTimeoutError:

            print("The Agent execution timed out.")
            break

        except AgentMaxStepsError:

            print("The Agent reached its execution limit.")
            continue

        except AgentResponseTruncatedError:

            print(
                "The model reached its output token limit. "
                "Try requesting a shorter response."
            )
            continue

        except Exception as error:

            print(
                f"Request failed: {type(error).__name__}"
            )
            continue

        # Display the successful response before
        # optional memory extraction.
        print(
            f"\nAssistant: {response}\n",
            flush=True,
        )

        # Persist the complete conversation.
        try:

            await asyncio.to_thread(
                conversation_manager.save,
                conversation,
            )

        except Exception as error:

            print(
                "Warning: Conversation was not saved: "
                f"{type(error).__name__}"
            )

            # Do not learn from an unsaved turn.
            continue

        # Learn only after successful persistence.
        if (
            memory_manager is not None
            and learning_enabled
        ):

            await learn_from_turn(
                memory_manager=memory_manager,
                conversation_id=conversation.id,
                user_message=user_input,
                timeout_seconds=(
                    memory_learning_timeout_seconds
                ),
            )

    print("Goodbye!")


async def main() -> None:

    project_root = Path(__file__).resolve().parents[1]

    load_dotenv(project_root / ".env")

    api_key = os.getenv("ANTHROPIC_API_KEY")

    if not api_key:
        print("ANTHROPIC_API_KEY is missing.")
        return

    workspace = project_root / "assistant_workspace"
    workspace.mkdir(exist_ok=True)

    configure_logging()

    database_path = (
        project_root / "data" / "assistant.db"
    )

    user_id = "local_user"
    model = "claude-haiku-4-5"

    conversation_store = SQLiteConversationStore(
        path=database_path,
    )

    conversation_manager = PersistentConversationManager(
        store=conversation_store,
        user_id=user_id,
    )

    async with AsyncAnthropic(
        api_key=api_key,
    ) as client:

        memory_manager = build_memory_manager(
            client=client,
            database_path=database_path,
            user_id=user_id,
            model=model,
            retrieval_k=5,
            max_context_characters=4000,
        )

        agent = build_agent(
            client=client,
            workspace=workspace,
            model=model,
            vector_store_path=(
                project_root / "data" / "chroma"
            ),
            conversation_store_path=database_path,
            user_id=user_id,
            context_window=32_000,
            max_output_tokens=1_024,
            context_safety_margin=2_000,
            min_excluded_turns=3,
            max_summary_updates=3,
            memory_manager=memory_manager,
            memory_retrieval_timeout_seconds=10.0,
        )

        await run_cli(
            agent=agent,
            conversation_manager=conversation_manager,
            memory_manager=memory_manager,
            learning_enabled=True,
            memory_learning_timeout_seconds=15.0,
        )


if __name__ == "__main__":
    asyncio.run(main())
