import asyncio
from contextlib import contextmanager
from dataclasses import dataclass
from ..capstone.models import Message
from ..capstone.protocols import ConversationStorage, StructuredLLMProvider
from ..rag.retriever import Retriever
from ..rag.context_builder import ContextBuilder, RAGContext
from ..rag.adaptive_query_router import AdaptiveQueryRouter
from ..rag.corrective_retriever import CorrectiveRetriever
from ..rag.evidence_evaluator import EvidenceEvaluator
from ..rag.query_transformation import QueryTransformer
from ..rag.transformed_retriever import TransformedRetriever
from ..memory.memory_context_builder import MemoryContextBuilder
from ..memory.semantic_memory_retriever import SemanticMemoryRetriever

@dataclass(frozen=True)
class ScopedSession:
    principal_id: str
    storage: ConversationStorage
    # Trusted registration: isolated document index and local-only embeddings.
    retriever: Retriever | None = None
    memory_retriever: SemanticMemoryRetriever | None = None
    # Server-side registration only. Both retrievers must share the same owner scope
    # and use local embeddings. ParentChildRetriever can be supplied as the retriever.
    corrective_rag: bool = False
    dense_retriever: Retriever | None = None

    def __post_init__(self):
        if type(self.corrective_rag) is not bool:
            raise ValueError('Expected boolean corrective retrieval configuration')

class ContextService:
    def __init__(self, sessions):
        self._sessions = dict(sessions)
        self._locks = {key: asyncio.Lock() for key in self._sessions}
        self._documents = ContextBuilder(max_characters=4000)
        self._memory = MemoryContextBuilder(max_characters=2000)

    def resolve(self, session_id, principal_id):
        session = self._sessions.get(session_id)
        if session is None or session.principal_id != principal_id:
            raise PermissionError('Session unavailable')
        return session, self._locks[session_id]

    async def documents(self, session, query, *,
                        provider: StructuredLLMProvider | None = None,
                        history: tuple[Message, ...] = ()):
        if session.retriever is None:
            return RAGContext('', ())
        if not session.corrective_rag:
            return self._documents.build(await asyncio.to_thread(session.retriever.retrieve, query, 5))
        # The application must supply the per-request privacy-restricted provider.
        # Never silently bypass the evidence gate when corrective retrieval is enabled.
        if provider is None or not query.strip() or len(query.strip()) > 4000:
            return RAGContext('', ())
        transformed = TransformedRetriever(session.retriever, QueryTransformer(provider),
                                           dense_retriever=session.dense_retriever)
        corrective = CorrectiveRetriever(AdaptiveQueryRouter(provider), transformed,
                                        EvidenceEvaluator(provider))
        result = await corrective.retrieve(query, history=history, context_builder=self._documents)
        return result.context if result.is_sufficient and result.context is not None else RAGContext('', ())

    async def memory(self, session, query):
        if session.memory_retriever is None:
            return ''
        results = await asyncio.to_thread(session.memory_retriever.retrieve, session.principal_id, query, 5)
        return self._memory.build([r for r in results if r.memory.user_id == session.principal_id]).text

    @contextmanager
    def scoped_registration(self, session_id, session):
        # API session manager must hold its owner-scoped lease throughout.
        if session_id in self._sessions:
            raise RuntimeError('Session already registered')
        self._sessions[session_id] = session
        self._locks[session_id] = asyncio.Lock()
        try:
            yield
        finally:
            self._sessions.pop(session_id, None)
            self._locks.pop(session_id, None)
