# POSIX sh is required — ships with Git for Windows; native on macOS and Linux
set shell := ["sh", "-c"]

# justfile (repo root) — requires: just, docker compose v2
compose := "docker compose -f infra/docker-compose.yml"
dev     := compose + " -f infra/docker-compose.dev.yml"

up:
    {{dev}} up -d

up-prod:
    {{compose}} up -d --build

down:
    {{dev}} down

migrate:
    {{dev}} exec backend uv run alembic upgrade head

seed:
    {{dev}} exec backend uv run python -m scripts.seed

ingest:
    {{dev}} exec worker uv run python -m scripts.enqueue_ingestion

test:
    {{dev}} exec backend uv run pytest && {{dev}} exec frontend pnpm test

logs svc:
    {{dev}} logs -f {{svc}}

psql:
    {{dev}} exec postgres psql -U pathword pathword

reset-db:
    {{dev}} down -v
    {{dev}} up -d  # postgres must declare a healthcheck and backend must use depends_on: condition: service_healthy, otherwise just migrate races a not-yet-ready Postgres
    just migrate
    just seed

# ---------------------------------------------------------------------------
# Phase 6 — one-command demo, observability, security, eval gates (§10, §12)
# ---------------------------------------------------------------------------

# Cold-start the full prod stack end to end: build + up, migrate, seed the demo
# users/competitors/source, then ingest the synthetic corpus (real OpenAI spend).
# After it finishes, the daily-briefing and hourly-trend crons populate the rest;
# trigger them now from /settings (admin) or `just trigger-jobs`.
demo:
    test -f .env || cp .env.example .env
    {{compose}} up -d --build
    {{compose}} exec backend uv run alembic upgrade head
    {{compose}} exec backend uv run python -m scripts.seed
    {{compose}} exec worker uv run python -m scripts.enqueue_ingestion
    @echo "Demo stack up. UI http://localhost:3000  API http://localhost:8000/api/v1/docs"
    @echo "Optional: 'just observability' for Prometheus+Grafana; 'just trigger-jobs' for briefing/trends."

# Backfill the intelligence surfaces (insights/alerts/briefings/trends) by running
# the REAL agents over the historical corpus (#36) — the as-of-now crons find
# nothing because the synthetic corpus is months old. Real OpenAI spend; --dry-run
# to preview. NOT fabrication — every value is computed by the production agents.
populate *ARGS:
    {{compose}} exec worker uv run python -m scripts.populate_intelligence {{ARGS}}

# Trigger the briefing + trend-detection cron jobs on demand (admin endpoints).
trigger-jobs:
    {{compose}} exec worker uv run python -c "import asyncio; from arq import create_pool; from arq.connections import RedisSettings; from app.core.config import get_settings; asyncio.run((lambda: (lambda p: [p.enqueue_job('compose_daily_briefing'), p.enqueue_job('detect_trends')])(create_pool(RedisSettings.from_dsn(get_settings().redis_url))))())" || echo "use /settings admin panel instead"

# Bring up the optional observability profile (Prometheus :9090, Grafana :3002).
observability:
    {{compose}} --profile observability up -d prometheus grafana
    @echo "Prometheus http://localhost:9090  Grafana http://localhost:3002 (admin/admin)"

# Fail if any secret-shaped value is committed to a tracked file (§13.3.2).
check-secrets:
    python scripts/check_no_secrets.py

# Burst the read surfaces and report p50/p95 latency + error rate (§12.4 Task 7).
load-smoke:
    python scripts/load_smoke.py

# Eval gates (§12.4.4). eval-quick: the DETERMINISTIC extraction eval (no
# LLM-as-judge) — fast enough for a prompt PR. eval-full: the whole golden set
# including the LLM-judged RAG eval (weekly). Both hit the real OpenAI API (cost
# money), so they are opt-in via the `evals` marker, never in the default `just test`.
eval-quick:
    {{dev}} exec backend uv run pytest -m evals tests/evals/test_extraction_eval.py -q

eval-full:
    {{dev}} exec backend uv run pytest -m evals tests/evals -q
