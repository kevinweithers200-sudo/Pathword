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
