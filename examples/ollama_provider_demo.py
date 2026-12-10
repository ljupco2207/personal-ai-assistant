import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
import httpx
from personal_ai_assistant.capstone.ollama_provider import OllamaProvider
from personal_ai_assistant.capstone.models import Message, Role
from personal_ai_assistant.capstone.structured_models import IntentResult
from personal_ai_assistant.capstone.tool_call_models import ToolMessage
from personal_ai_assistant.capstone.service import AssistantService
from personal_ai_assistant.capstone.storage import JSONConversationStorage
from personal_ai_assistant.capstone.logging_config import configure_logging


async def main():
    configure_logging()
    async with httpx.AsyncClient(timeout=120, trust_env=False) as client:
        provider = OllamaProvider(client)
        messages = [Message(Role.USER, 'Explain RAG in 50 words.')]
        print('Standard:', (await provider.generate(messages)).message.content)
        print('Streaming: ', end='', flush=True)
        async for chunk in provider.stream(messages):
            print(chunk, end='', flush=True)
        print()
        print('Structured:', await provider.generate_structured([
            Message(Role.SYSTEM, 'Classify intent as reminder, calendar or general.'),
            Message(Role.USER, 'Remind me to call John tomorrow.')], IntentResult))
        tools = [{'name':'multiply','description':'Multiply two integers', 'input_schema':{'type':'object','properties':{'a':{'type':'integer'},'b':{'type':'integer'}},'required':['a','b'],'additionalProperties':False}}]
        history = [ToolMessage(role='system', content='Use multiply for multiplication.'), ToolMessage(role='user', content='What is 125 multiplied by 48?')]
        result = await provider.generate_with_tools(history, tools)
        print('Tool request:', result.model_dump_json())
        if len(result.message.tool_calls) != 1:
            raise RuntimeError('Expected one tool request')
        call = result.message.tool_calls[0]
        # Demo-only fixed allowlist and exact argument check; no arbitrary execution.
        if call.name != 'multiply' or call.arguments != {'a':125,'b':48} or any(type(v) is not int for v in call.arguments.values()):
            raise RuntimeError('Unexpected demo tool request')
        history.extend([result.message, ToolMessage(role='tool', tool_call_id=call.id, tool_name=call.name, content=str(125*48))])
        final = await provider.generate_with_tools(history, [])
        if final.message.tool_calls:
            raise RuntimeError('Unexpected follow-up tool request')
        print('Tool result:', final.message.content)
        with TemporaryDirectory() as directory:
            storage = JSONConversationStorage(Path(directory)/'conversation.json')
            service = AssistantService(provider, storage)
            print('Service:', (await service.send_message('My name is Alex.')).message.content)
            async for chunk in service.stream_message('What is my name?'):
                print(chunk, end='', flush=True)
            print('\nStored messages:', len(await storage.load()))


if __name__ == '__main__':
    asyncio.run(main())
