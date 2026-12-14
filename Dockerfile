
FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /usr/local/bin/uv

WORKDIR /app

ENV UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1

COPY pyproject.toml uv.lock ./

RUN uv sync --locked --no-dev --no-install-project

COPY README.md ./
COPY src ./src

RUN uv sync --locked --no-dev --no-editable

FROM python:3.12-slim

WORKDIR /app

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN groupadd --system assistant && \
    useradd --system --gid assistant --create-home assistant

COPY --from=builder /app/.venv /app/.venv

COPY alembic.ini ./
COPY migrations ./migrations

COPY examples/production_api_demo.py \
     examples/api_demo.py \
     examples/api_persistence_demo.py \
     examples/api_token_demo.py \
     ./examples/

RUN mkdir -p /app/state && chown assistant:assistant /app/state

USER assistant

EXPOSE 8000

CMD ["uvicorn", "examples.production_api_demo:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--timeout-graceful-shutdown", "160"]
