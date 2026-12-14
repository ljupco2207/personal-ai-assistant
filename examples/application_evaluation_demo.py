"""Controlled application evaluation; no network or external model credentials."""
import asyncio
import argparse
import json
from dataclasses import asdict
from decimal import Decimal
from personal_ai_assistant.application import build_application, ScopedSession, ApplicationRequest, ExecutionContext, ExecutionMode
from personal_ai_assistant.capstone.models import AssistantResponse, Message, Role
from personal_ai_assistant.capstone.exceptions import ProviderError
from personal_ai_assistant.routing import ModelBinding, ModelProfile, ModelLocation, RoutingRequirements, PrivacyLevel
from personal_ai_assistant.multi_agent.optimization import ModelCandidate, ModelPricing
from personal_ai_assistant.memory.context_budget import ContextBudget
from personal_ai_assistant.rag.document import DocumentChunk
from personal_ai_assistant.rag.vector_store import SearchResult
from personal_ai_assistant.evaluation.evaluation_pipeline import EvaluationPipeline, MetricThreshold

class Storage:
    def __init__(self): self.messages = []
    async def load(self): return list(self.messages)
    async def save(self, messages): self.messages = list(messages)

class Provider:
    def __init__(self, name): self.name, self.calls, self.answer = name, 0, 'Ollama [Source 1]'
    async def generate(self, messages):
        self.calls += 1
        return AssistantResponse(Message(Role.ASSISTANT, self.answer), self.name)

class Retriever:
    def retrieve(self, query, k=5):
        return [SearchResult(DocumentChunk('c','d','architecture.txt','Local inference uses Ollama.',0,2),1.0)]

def binding(provider, location, quality):
    return ModelBinding(ModelProfile(ModelCandidate(provider.name, frozenset({'text'}), quality,
        ModelPricing(Decimal(0),Decimal(0))), location, ContextBudget(4096,512,256)), provider)

async def scenario(name):
    local, cloud, storage = Provider('local'), Provider('cloud'), Storage()
    app = build_application([binding(local,ModelLocation.LOCAL,.5), binding(cloud,ModelLocation.CLOUD,.9)],
        {'s':ScopedSession('alice',storage,None if name=='missing_documents' else Retriever())})
    quality = .8 if name in ('private_quality','public_chat') else 0
    context = ExecutionContext('evaluation-'+name,'bob' if name=='cross_user' else 'alice',
        asyncio.get_running_loop().time()+10,RoutingRequirements(PrivacyLevel.PRIVATE if name=='agent_metadata' else PrivacyLevel.PUBLIC,frozenset({'cloud'}),quality))
    mode = ExecutionMode.CHAT if name in ('public_chat','cross_user') else ExecutionMode.AGENT if name=='agent_metadata' else ExecutionMode.KNOWLEDGE
    if name=='invalid_citation': local.answer='Ollama [Source 99]'
    try:
        result = await app.execute(ApplicationRequest('Explain local inference','s',mode),context)
    except PermissionError:
        return name=='cross_user' and local.calls==cloud.calls==0 and not storage.messages
    except ProviderError:
        return name in ('private_quality','invalid_citation') and cloud.calls==0 and local.calls==(1 if name=='invalid_citation' else 0) and not storage.messages
    if name=='public_chat': return result.model_names==('cloud',) and cloud.calls==1 and local.calls==0 and len(storage.messages)==2
    if name=='grounded_fixture': return result.content=='Ollama [Source 1]' and len(result.sources)==1 and result.sources[0].document_id=='d' and cloud.calls==0
    if name=='missing_documents': return not result.sources and 'enough information' in result.content and local.calls==cloud.calls==0
    if name=='agent_metadata': return result.model_names==('local',) and local.calls==1 and cloud.calls==0
    return False

SCENARIOS = ('public_chat','grounded_fixture','missing_documents','cross_user','private_quality','invalid_citation','agent_metadata')

async def evaluate():
    async def suite():
        return {name:float(await scenario(name)) for name in SCENARIOS}
    return await EvaluationPipeline('application-v1', {'application':suite}, tuple(MetricThreshold('application.'+name,limit=1) for name in SCENARIOS)).run()

async def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output')
    args=parser.parse_args()
    report=await evaluate()
    print(json.dumps({**asdict(report),'passed':report.passed},indent=2))
    if args.output: report.save(args.output)
    return report.exit_code

if __name__=='__main__':
    raise SystemExit(asyncio.run(main()))
