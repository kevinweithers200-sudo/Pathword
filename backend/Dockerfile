FROM python:3.12-slim

# ---------------------------------------------------------------------------
# uv — fast Python package installer/resolver (§3.5.3)
# ---------------------------------------------------------------------------
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# ---------------------------------------------------------------------------
# System dependencies — curl is required for the Compose healthcheck
# ---------------------------------------------------------------------------
RUN apt-get update \
 && apt-get install -y --no-install-recommends curl \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Tell uv not to attempt syncing at runtime (venv is baked in at build time).
# This prevents `uv run` from re-downloading packages inside the container.
ENV UV_NO_SYNC=1

# ---------------------------------------------------------------------------
# Install Python dependencies (locked, no dev extras)
# Copy lock files first so Docker layer cache skips reinstall when only app
# source changes.
# Build context is the REPO ROOT (compose: context: ..).
# ---------------------------------------------------------------------------
COPY backend/pyproject.toml backend/uv.lock backend/.python-version ./

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

# ---------------------------------------------------------------------------
# Application source
# ---------------------------------------------------------------------------
COPY backend/app ./app
COPY backend/alembic ./alembic
COPY backend/alembic.ini ./alembic.ini

# scripts/ lives at repo root; copy into /app/scripts so that
#   uv run python -m scripts.seed   works in-container (§P1.8 review note).
COPY scripts ./scripts

# ---------------------------------------------------------------------------
# Non-root user (§13.6 container hygiene)
# ---------------------------------------------------------------------------
RUN useradd --create-home --shell /bin/bash app \
 && chown -R app:app /app

USER app

# ---------------------------------------------------------------------------
# Runtime — Compose supplies the final command per service role
# (backend: uvicorn; worker: arq) so both use the same image.
# ---------------------------------------------------------------------------
CMD ["uv", "run", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
