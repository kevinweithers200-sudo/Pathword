# =============================================================================
# Stage 1 — builder
# Install Python dependencies into an isolated venv using uv.
# Build context is the REPO ROOT (compose: context: ..).
# =============================================================================
FROM python:3.12-slim AS builder

# Bring in the uv binary from its official image.
COPY --from=ghcr.io/astral-sh/uv:0.11.19 /uv /uvx /bin/

WORKDIR /app

# Tell uv where to create/find the project venv.
ENV UV_PROJECT_ENVIRONMENT=/app/.venv

# Copy lock files first so Docker layer cache skips reinstall when only app
# source changes.
COPY backend/pyproject.toml backend/uv.lock backend/.python-version ./

# Install locked production dependencies only.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

# =============================================================================
# Stage 2 — runtime
# Clean slate: copy only the venv + source; run as non-root.
# =============================================================================
FROM python:3.12-slim

# ---------------------------------------------------------------------------
# System dependencies — curl is required for the Compose healthcheck
# ---------------------------------------------------------------------------
RUN apt-get update \
 && apt-get install -y --no-install-recommends curl \
 && rm -rf /var/lib/apt/lists/*

# Bring in the uv binary so that `uv run alembic ...` and
# `uv run python -m scripts.seed` work inside the container (§P1.8).
COPY --from=ghcr.io/astral-sh/uv:0.11.19 /uv /uvx /bin/

WORKDIR /app

# ---------------------------------------------------------------------------
# Non-root user (§13.6 container hygiene)
# Must be created before COPY --chown=app:app so the name resolves.
# ---------------------------------------------------------------------------
RUN useradd --create-home --shell /bin/bash app

# Copy the pre-built venv from the builder stage.
COPY --chown=app:app --from=builder /app/.venv /app/.venv

# ---------------------------------------------------------------------------
# Runtime environment
#   UV_NO_SYNC=1            — never attempt to re-sync deps at runtime
#   UV_PROJECT_ENVIRONMENT  — tells uv where the venv lives
#   PATH                    — makes venv binaries callable without "uv run"
# ---------------------------------------------------------------------------
ENV UV_NO_SYNC=1 \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    PATH="/app/.venv/bin:$PATH"

# uv run needs the project manifest to resolve the venv path.
# uv.lock is omitted — UV_NO_SYNC=1 means it is dead weight at runtime.
COPY --chown=app:app backend/pyproject.toml ./

# Application source
COPY --chown=app:app backend/app ./app
COPY --chown=app:app backend/alembic ./alembic
COPY --chown=app:app backend/alembic.ini ./alembic.ini

# scripts/ lives at repo root; copy into /app/scripts so that
#   uv run python -m scripts.seed   works in-container (§P1.8 review note).
COPY --chown=app:app scripts ./scripts

USER app

# ---------------------------------------------------------------------------
# Runtime — Compose supplies the final command per service role
# (backend: uvicorn; worker: arq) so both use the same image.
# ---------------------------------------------------------------------------
CMD ["uv", "run", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
