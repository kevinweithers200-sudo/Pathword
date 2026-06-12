# Pathword — Day-One Onboarding

Goal: a new engineer goes from a clean machine to a **running, logged-in stack in
under an hour**. Everything below is the real, only-supported path — there is no
second way to start the system.

## 1. Prerequisites (~10 min)

| Tool | Why | Check |
|---|---|---|
| Docker + Docker Compose v2 | Runs the whole stack | `docker compose version` |
| `just` | The single task runner | `just --version` |
| Git | Clone + the secret-scan/`just` recipes | `git --version` |
| An OpenAI API key | The only external credential (ingestion, RAG, briefings) | — |

For **backend/frontend development** (not just running the demo) also install
[`uv`](https://docs.astral.sh/uv/) (Python) and `pnpm` (via `corepack enable`).

> The corpus is 100% synthetic and local. No customer/proprietary data exists, and
> none is sent to OpenAI (§13.3.1).

## 2. Configure secrets (~5 min)

```bash
git clone <repo> pathword && cd pathword
cp .env.example .env
```

Edit `.env`:

- `OPENAI_API_KEY=sk-...` — required.
- `JWT_SECRET=` — **at least 32 characters** (the API refuses to boot otherwise, §13.1/§13.6).
- `REDIS_PASSWORD` / `REDIS_URL` — the URL must embed the same password (`redis://:<pw>@redis:6379/0`).

`.env` is git-ignored. A CI job (`scripts/check_no_secrets.py`) fails the build if a
real secret is ever committed; run it yourself with `just check-secrets`.

## 3. Bring up the stack (~20 min, mostly ingestion)

```bash
just demo
```

This cold-starts everything in one command: builds the images, starts
postgres + redis + backend + worker + frontend, runs migrations, seeds the demo
users/competitors/source, and ingests the synthetic corpus (the slow step — real
OpenAI calls). Equivalent manual sequence: `just up-prod && just migrate && just
seed && just ingest`.

When it finishes:

- **App:** http://localhost:3000
- **API docs (Swagger):** http://localhost:8000/api/v1/docs
- **Health:** http://localhost:8000/api/v1/health → `{"status":"ok",...}`

The daily-briefing (06:00 UTC) and hourly-trend crons populate briefings/trends over
time; trigger them now with `just trigger-jobs` or the admin **Settings** panel.

## 4. Log in

Four seeded demo users share the password **`Pathword!Demo1`**:

| Email | Role | Lands on |
|---|---|---|
| `admin@pathword.local` | admin | /dashboard (sees the admin ingestion panel) |
| `analyst@pathword.local` | analyst | /dashboard |
| `pm@pathword.local` | product_manager | /dashboard |
| `exec@pathword.local` | executive | /briefings |

A hard reload starts unauthenticated by design (the access token is memory-only) and
silently restores via the httpOnly refresh cookie (§13.1).

## 5. Optional: observability

```bash
just observability   # Prometheus :9090, Grafana :3002 (admin/admin)
```

Grafana auto-loads the **Pathword Overview** dashboard (API rate/p95, LLM cost by
agent, ingestion throughput, queue depth). Raw metrics: backend
`http://localhost:8000/metrics`, worker `http://localhost:9191/metrics`.

## 6. Developer inner loop

**Backend** (from `backend/`):

```bash
uv run ruff format . && uv run ruff check . && uv run mypy app && uv run pytest
```

The eval suite hits real OpenAI and is deselected by default; run it explicitly with
`just eval-quick` (deterministic) / `just eval-full`.

**Frontend** (from `frontend/`):

```bash
pnpm run typecheck && pnpm run lint && pnpm run build
pnpm generate:api        # regenerate src/types/api.ts after any backend schema change
pnpm test:e2e            # Playwright smoke against the live stack (port 3100)
```

**Confidence checks:** `just check-secrets`, `just load-smoke`.

## 7. Where things live

- `backend/app/` — FastAPI API, ARQ worker, LangGraph agents, LLM provider.
- `frontend/src/` — Next.js 15 App Router SPA (calls the API directly, §8.6).
- `infra/` — Docker Compose, Prometheus/Grafana provisioning.
- `scripts/` — seed, ingest, load smoke, secret scan.
- `docs/` — this file, `runbook.md`, `demo-script.md`, `rbac-matrix.md`.
- The authoritative spec is `docs/superpowers/plans/2026-06-10-market-intelligence-platform-mvp.md`.

Stuck? See `runbook.md` for common failures (stuck documents, ARQ backlog, 429 storms).
