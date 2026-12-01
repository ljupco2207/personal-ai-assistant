
# Personal AI Assistant

## Project Overview

A Python-based AI assistant that combines large language
models, autonomous tool execution, conversation management,
and retrieval-augmented generation (RAG).

## Technology Stack

- Python 3.12
- uv package manager
- Anthropic Claude API
- Pydantic
- asyncio
- pytest
- NumPy
- Sentence Transformers
- ChromaDB
- BM25
- PyPDF
- Transformers

## Implemented Features

### LLM and Agent Capabilities

- LLM API integration
- Structured outputs
- Conversation management
- Context management
- Autonomous tool calling
- Parallel tool execution
- Tool argument validation
- Tool permissions
- Human approval
- Resource-level authorization
- Execution timeouts
- Structured logging
- Command-line interface

### Retrieval-Augmented Generation

- Local embedding models
- Semantic similarity search
- Document loading (TXT, Markdown, PDF)
- Token-based document chunking
- Chunk overlap
- Persistent vector database
- Incremental document indexing
- BM25 keyword retrieval
- Hybrid retrieval
- Reciprocal Rank Fusion
- Optional cross-encoder reranking
- Context building and budgeting
- Source citation metadata
- Grounded answer generation
- Insufficient evidence handling
- Agentic RAG
- Autonomous multi-document retrieval

### Evaluation and Testing

- Automated unit and integration tests
- Retrieval evaluation
- Precision and Recall
- Hit Rate
- Mean Reciprocal Rank
- Mean Average Precision
- nDCG
- LLM-as-a-judge evaluation
- Faithfulness and correctness evaluation
- Citation validity and support evaluation
- Abstention evaluation
- Token consumption monitoring
- Latency measurement

## Current Progress

Modules 1 through 6 completed.

Module 6 final assessment: 20/20.
Live Agentic RAG scenarios: 7/7 passed.
All automated tests passed.

## Current Limitations

- Long-term persistent memory is not implemented.
- Knowledge indexing is synchronized at startup.
- Agent citation validation needs improvement.
- Document-level access control needs implementation.
- Evaluation datasets need expansion.
- Additional production security testing is required.

## Upcoming Features

- Persistent conversation memory
- Short-term and long-term memory
- Semantic memory retrieval
- Conversation summarization
- Multi-agent orchestration
- Agent frameworks and MCP
- Advanced AI evaluation and security
- Backend APIs and deployment
- Hybrid local and cloud models
- Production-ready AI assistant
