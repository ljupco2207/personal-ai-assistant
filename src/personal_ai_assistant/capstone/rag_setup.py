
from pathlib import Path

from personal_ai_assistant.rag.local_embedding_provider import (
    LocalEmbeddingProvider,
)
from personal_ai_assistant.rag.chroma_vector_store import (
    ChromaVectorStore,
)
from personal_ai_assistant.rag.document_loader import (
    DocumentLoader,
)
from personal_ai_assistant.rag.text_chunker import (
    TextChunker,
)
from personal_ai_assistant.rag.document_ingestion import (
    DocumentIngestionService,
)
from personal_ai_assistant.rag.document_indexing import (
    DocumentIndexingService,
)
from personal_ai_assistant.rag.retriever import (
    SemanticRetriever,
)
from personal_ai_assistant.rag.keyword_retriever import (
    KeywordRetriever,
)
from personal_ai_assistant.rag.rank_fusion import (
    ReciprocalRankFusion,
)
from personal_ai_assistant.rag.hybrid_retriever import (
    HybridRetriever,
)
from personal_ai_assistant.rag.context_builder import (
    ContextBuilder,
)
from personal_ai_assistant.capstone.knowledge_search_tool import (
    KnowledgeSearchTool,
)


def build_knowledge_search_tool(
    workspace: Path,
    vector_store_path: Path,
) -> KnowledgeSearchTool:

    embedding_provider = LocalEmbeddingProvider()

    vector_store = ChromaVectorStore(
        path=vector_store_path,
        model_id=embedding_provider.model_id,
        dimensions=embedding_provider.dimensions,
    )

    ingestion = DocumentIngestionService(
        loader=DocumentLoader(),
        chunker=TextChunker(
            model_name=embedding_provider.model_id,
        ),
    )

    indexing = DocumentIndexingService(
        ingestion=ingestion,
        embedding_provider=embedding_provider,
        vector_store=vector_store,
    )

    indexing.synchronize(workspace)

    chunks = ingestion.ingest_directory(workspace)

    semantic_retriever = SemanticRetriever(
        embedding_provider=embedding_provider,
        vector_store=vector_store,
    )

    keyword_retriever = KeywordRetriever(
        chunks=chunks,
    )

    hybrid_retriever = HybridRetriever(
        semantic_retriever=semantic_retriever,
        keyword_retriever=keyword_retriever,
        rank_fusion=ReciprocalRankFusion(
            rank_constant=60.0,
        ),
        candidate_k=20,
    )

    context_builder = ContextBuilder(
        max_characters=12000,
    )

    return KnowledgeSearchTool(
        retriever=hybrid_retriever,
        context_builder=context_builder,
    )
