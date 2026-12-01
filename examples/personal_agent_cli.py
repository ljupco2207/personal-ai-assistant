
import asyncio
import os

from pathlib import Path

from anthropic import AsyncAnthropic
from dotenv import load_dotenv

from personal_ai_assistant.capstone.agent import (
    Agent,
    AgentTimeoutError,
    AgentMaxStepsError,
)
from personal_ai_assistant.capstone.app_setup import (
    build_agent,
)
from personal_ai_assistant.capstone.conversation import (
    Conversation,
)
from personal_ai_assistant.capstone.logging_config import (
    configure_logging,
)


def print_help() -> None:
    print("""
Available commands:

/help       Show available commands
/history    Show conversation history
/stats      Show conversation statistics
/clear      Start a new conversation
/exit       Exit the assistant

Enter any other text to talk to the AI Agent.
""")


def print_history(conversation: Conversation) -> None:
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


def print_stats(conversation: Conversation) -> None:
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


async def run_cli(agent: Agent) -> None:
    conversation = Conversation()

    print("\nPersonal AI Assistant")
    print("Type /help for available commands.\n")

    while True:
        try:
            user_input = (
                await asyncio.to_thread(input, "You: ")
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

            case "/clear":
                conversation = Conversation()
                print("New conversation started.")
                continue

        try:
            response = await agent.run(
                user_message=user_input,
                conversation=conversation,
            )

            print(f"\nAssistant: {response}\n")

        except AgentTimeoutError:
            print("The Agent execution timed out.")
            # Stop rather than risk competing console
            # input after a cancelled approval prompt.
            break

        except AgentMaxStepsError:
            print("The Agent reached its execution limit.")

        except Exception as error:
            print(
                f"Request failed: {type(error).__name__}"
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

    async with AsyncAnthropic(api_key=api_key) as client:
        agent = build_agent(
            client=client,
            workspace=workspace,
            vector_store_path=project_root / "data" / "chroma",
        )

        await run_cli(agent)


if __name__ == "__main__":
    asyncio.run(main())
