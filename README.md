# Personal AI Assistant

A production-oriented Python AI engineering project exploring hybrid local/cloud inference, retrieval-augmented generation (RAG), multi-agent orchestration, secure tool execution and evaluation. The deployed configuration runs a single-worker FastAPI service backed by PostgreSQL and native Ollama inference.

## Architecture

```mermaid
flowchart TD
    Client --> API[FastAPI: JWT, sessions, SSE]
    API --> App[Application orchestration: privacy, context, deadlines]
    App --> Chat[Chat]
    App --> Knowledge[Knowledge / RAG]
    App --> Agent[Agent execution]
    Chat --> Router[Hybrid model routing]
    Knowledge --> Router
    Agent --> Router
    Agent --> Tools[Authorized tools / durable operations]
    Router --> Local[Ollama]
    Router --> Cloud[Anthropic - explicit authorization]
    API --> PG[(PostgreSQL)]
    Agent --> SQLite[(SQLite workflow storage)]
```

This is the logical platform architecture. The default Docker composition enables local inference and persistent conversations; cloud routing, retrieval and durable tool backends require separate configuration or demonstrations.

## Quick start (macOS with Docker Desktop)

Prerequisites: Python 3.12, uv, Docker Compose, and native Ollama. Start Ollama and download the model:

```sh
ollama pull llama3.1:8b
uv sync --locked --python 3.12
```

For a fresh deployment only, create independent secrets (do not overwrite an existing `.env` or change a database password without coordinating with PostgreSQL):

```sh
(umask 077; set -C; printf 'POSTGRES_PASSWORD=%s\nASSISTANT_JWT_SECRET=%s\nOLLAMA_BASE_URL=http://host.docker.internal:11434\n' "$(openssl rand -hex 32)" "$(openssl rand -hex 32)" > .env)
docker compose up -d --build
curl --fail http://127.0.0.1:8000/ready
```

The API binds to host loopback. Ollama runs outside Docker to retain Apple Silicon GPU acceleration. On other platforms, configure a trusted Ollama origin reachable from the container. Readiness does not guarantee model availability.

### Authenticated chat

The token helper is for local development, not a public identity provider. Keep tokens and secrets private.

```sh
export TOKEN="$(uv run --env-file .env python examples/api_token_demo.py demo-user)"
export SESSION_ID="$(curl --fail --silent --show-error -X POST http://127.0.0.1:8000/sessions -H "Authorization: Bearer $TOKEN" | python3 -c 'import json,sys; print(json.load(sys.stdin)["session_id"])')"
curl --fail --silent --show-error http://127.0.0.1:8000/application/execute \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d "{\"session_id\":\"$SESSION_ID\",\"mode\":\"chat\",\"message\":\"Explain dependency injection.\"}"
```

For streaming, use the same body and headers with `curl -N` and `/application/stream`. Streaming supports chat mode only and emits started, delta, and terminal done/error events. API documentation is available at `http://127.0.0.1:8000/docs`; metrics at `/metrics`.

Stop services with `docker compose down` (without `-v`, which deletes persistent volumes).

## Engineering capabilities

| Area | Implementation |
|---|---|
| Inference | Anthropic and Ollama adapters, structured output, streaming, tool calling |
| Retrieval | Document ingestion, embeddings, ChromaDB, BM25, hybrid search, reranking, citations |
| Memory | Conversation history, context budgeting, summarization and scoped memory components |
| Agents | Specialized agents, planning, delegation, custom workflows, LangGraph and MCP |
| Routing | Capability, quality, cost, context and privacy constraints; bounded fallback |
| Security | JWT ownership checks, default-deny cloud policy, tool/resource authorization, audit |
| Reliability | Timeouts, circuit breakers, admission control, checkpoints and operation records |
| Operations | FastAPI, SSE, SQLAlchemy, Alembic, PostgreSQL, SQLite, metrics, Docker and CI |

## Selected demonstrations

Run from the repository root after `uv sync --locked`. Local inference examples require running Ollama and the downloaded model.

```sh
uv run python examples/application_demo.py --mode chat
uv run python examples/application_demo.py --mode knowledge
uv run python examples/application_demo.py --mode agent
uv run python examples/hybrid_provider_demo.py
uv run python examples/durable_agent_demo.py --scenario success
uv run python examples/application_evaluation_demo.py
```

The knowledge demo uses a fixed retrieval fixture. The durable agent demo uses a simulated tool backend. Cloud inference is opt-in and may incur charges; the hybrid provider demo accepts `--cloud` for its public demo prompt and requires Anthropic credentials. See the individual examples for additional requirements.

For the versioned sample corpus, Docling ingestion, advanced retrieval and benchmark commands, see [Advanced RAG demonstrations](docs/advanced_rag.md).

## Repository layout

```text
src/personal_ai_assistant/
  api/             HTTP, authentication, persistence and metrics
  application/     Execution modes, context and privacy policy
  capstone/        Provider adapters and core AI services
  routing/         Hybrid model selection and fallback
  rag/             Document retrieval and grounding
  memory/          Conversation and memory components
  multi_agent/     Agents, planning, execution and persistence
  orchestration/   Workflow integration
  integrations/    External integrations including MCP
  security/        Tool authorization and audit
  evaluation/      Evaluation suites and gates
  benchmarking/    Inference and API measurement
examples/          Runnable demonstrations
assistant_workspace/  Sample retrieval and tool documents
migrations/        Database schema migrations
tests/             Automated regression suite
.github/workflows/ CI verification and Docker smoke tests
```

## Testing and evaluation

```sh
uv run --locked pytest -q
uv run --locked python examples/application_evaluation_demo.py --output evaluation_report.json
```

CI is configured to run the regression suite, deterministic application evaluation and a dependent Docker smoke test. The smoke test does not require a live LLM. Hosted CI execution must be verified separately.

## Verified results and limitations

The local capstone deployment baseline recorded 1,602 passing tests, seven passing deterministic application evaluation gates and eleven successful deployment checks. On an Apple Silicon MacBook Air M4 with 16 GB unified memory, native Ollama reported 100% GPU allocation for Llama 3.1 8B. One deployed streaming request recorded 274 ms server-side first-delta latency and 3.56 s total request duration. These are individual observations, not production SLOs. Conversation history and a SQLite volume probe survived API container replacement.

The current deployment is single-worker because session locks and inference admission controls are process-local. The default Docker application does not wire a live retrieval backend, cloud provider or durable tool backend. Workflow volume persistence is not proof of automatic crash recovery or distributed exactly-once execution. Live model quality can vary; deterministic evaluation does not eliminate hallucinations. Remote deployment, distributed coordination, sustained load, and live interrupted-workflow recovery remain future validation work.
