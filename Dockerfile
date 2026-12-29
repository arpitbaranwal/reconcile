FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

RUN addgroup --system appgroup \
    && adduser --system --home /app --ingroup appgroup appuser \
    && mkdir -p /app/data /app/dist \
    && chown -R appuser:appgroup /app

WORKDIR /app

ENV HOME=/app \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_CACHE_DIR=/tmp/uv-cache \
    UV_PYTHON_PREFERENCE=only-system \
    UV_PROJECT_ENVIRONMENT=/app/.venv

USER appuser

COPY --chown=appuser:appgroup pyproject.toml uv.lock README.md ./
COPY --chown=appuser:appgroup src/ ./src/

RUN uv sync --frozen --no-dev --no-cache --python python3.12

COPY --chown=appuser:appgroup evals/ablation_results.json ./evals/ablation_results.json
COPY --chown=appuser:appgroup evals/golden_v1.jsonl ./evals/golden_v1.jsonl
COPY --chown=appuser:appgroup evals/golden_v1_with_perturb.jsonl ./evals/golden_v1_with_perturb.jsonl
COPY --chown=appuser:appgroup evals/retrieval_eval_v1.jsonl ./evals/retrieval_eval_v1.jsonl
COPY --chown=appuser:appgroup docs/BENCHMARKS.md ./docs/BENCHMARKS.md
COPY --chown=appuser:appgroup scripts/docker_entrypoint.sh ./scripts/docker_entrypoint.sh

RUN sed -i 's/\r$//' /app/scripts/docker_entrypoint.sh \
    && chmod +x /app/scripts/docker_entrypoint.sh \
    && /app/.venv/bin/python -c "from filingdiff.api.app import app; print('Verified import:', app.title)"

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["/app/.venv/bin/python", "-c", "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8000\")}/api/health', timeout=4)"]

ENTRYPOINT ["/app/scripts/docker_entrypoint.sh"]
