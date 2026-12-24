FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    PORT=8000

COPY --from=ghcr.io/astral-sh/uv:0.13.15 /uv /uvx /bin/

WORKDIR /app

# Create non-root user for secure container execution
RUN useradd --create-home --shell /bin/bash app && chown app:app /app

# Copy dependency manifests first to leverage Docker layer caching
COPY --chown=app:app pyproject.toml uv.lock README.md LICENSE ./
COPY --chown=app:app riskscope ./riskscope

USER app

RUN uv sync --frozen --no-dev

COPY --chown=app:app reports/metrics.json ./reports/metrics.json

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD uv run --no-sync python -c "import os, urllib.request; port = os.getenv('PORT', '8000'); urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=3)" || exit 1

# Use `exec` so uvicorn becomes PID 1 and receives SIGTERM directly
CMD ["sh", "-c", "exec uv run --no-sync uvicorn riskscope.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
