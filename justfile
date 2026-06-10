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
    {{dev}} up -d
    just migrate
    just seed
