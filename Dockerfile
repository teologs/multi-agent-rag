# Three stages: the builder resolves the locked dependencies, the runtime image (the last stage,
# so the default build target) only copies them; the notebook image runs the demo notebook.

FROM python:3.12-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.8 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
# Dependencies first, so a code change does not reinstall them.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY rag_system ./rag_system
RUN uv sync --frozen --no-dev

# The demo notebook with only Docker installed (`docker compose --profile notebook run --rm notebook`).
# The image holds the locked dependencies including the development group (Jupyter) but no code:
# the repository is mounted at /app, so the notebook reads the corpus, the scenario catalogue and
# the recordings from it and writes its executed copy back into notebooks/. Git is installed for
# the scenario that checks that no secret is tracked. It runs as root so that it can write into
# the mount whatever the host user's id is; it is a one-shot local job, not a service.
FROM python:3.12-slim AS notebook
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/* \
    && git config --system --add safe.directory /app
COPY --from=ghcr.io/astral-sh/uv:0.8 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never UV_PROJECT_ENVIRONMENT=/opt/venv
WORKDIR /opt/build
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project
WORKDIR /app
ENV PATH="/opt/venv/bin:$PATH" PYTHONPATH=/app PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
CMD ["jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace", \
     "--ExecutePreprocessor.timeout=300", "notebooks/demo.ipynb"]

FROM python:3.12-slim AS runtime
RUN useradd --system --create-home --uid 10001 app
WORKDIR /app
COPY --from=builder --chown=app:app /app/.venv ./.venv
COPY --chown=app:app rag_system ./rag_system
COPY --chown=app:app scripts ./scripts
COPY --chown=app:app data ./data
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
USER app
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=15s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"
CMD ["uvicorn", "rag_system.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
