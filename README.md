# Pathword

**AI-powered market intelligence for banking & fintech teams.** Pathword ingests
competitor press releases, regulatory filings, earnings calls, and industry news,
runs a pipeline of LangGraph agents to extract structured events, entities, topics,
trends, and strategic impact assessments, and surfaces it all through a Next.js
dashboard with grounded, citation-verified RAG chat.

The entire platform runs **locally via Docker Compose** — no cloud account required
beyond an OpenAI API key. The corpus is 100% synthetic, so no real customer or
proprietary data ever leaves your machine.

---

## Highlights

- **Grounded RAG chat** — hybrid retrieval (pgvector + Postgres full-text + Reciprocal
  Rank Fusion), a gpt-5-mini listwise reranker, and a research agent that **verifies
  every citation against its source chunk before the answer ships**. Click any citation
  to jump to the supporting document.
- **Autonomous intelligence agents** — an ingestion pipeline (chunk → embed → extract
  entities/events → classify topics → summarize), a z-score **trend detector**, an
  **impact-assessment** agent producing cited recommendations, an **alert** agent, and a
  persona-aware **daily-briefing** composer (analyst / product-manager / executive
  variants).
- **Full operator surface** — admin ingestion triggers, per-call LLM **cost tracking**,
  an append-only **audit trail**, and on-demand briefing/insight regeneration.
- **Production-grade auth & RBAC** — bcrypt + HS256 JWTs, refresh-token **rotation with
  reuse detection** behind an httpOnly `SameSite=Strict` cookie, a Redis token denylist,
  login rate limiting, and a server-side **role matrix enforced on every endpoint**
  (with a parametrized test that asserts the full grid).
- **Observability** — Prometheus metrics (API latency/throughput, documents by status,
  LLM cost by agent, worker queue depth & ingestion histograms), an auto-provisioned
  Grafana dashboard, and an optional Langfuse tracing hook.
- **Quality gates** — a 50-question RAG eval (faithfulness, answer relevance, citation
  precision/validity, refusal correctness) and a labeled extraction eval, wired into CI
  alongside lint/type/test, dependency audits, and a secret scanner.

---

## Architecture

```
                     Browser (Next.js 15 SPA)
                            │  Bearer access token (memory) + httpOnly refresh cookie
                            ▼
                  FastAPI  ──────────────►  Postgres 16 + pgvector
                  /api/v1                    (documents, events, trends,
                     │  enqueue                insights, alerts, briefings,
                     ▼                         chat, audit_log, llm_calls)
                  Redis 7  ──►  ARQ worker  ──►  LangGraph agents  ──►  OpenAI
                  (queue +         (ingestion, trend, intelligence,
                   denylist)        alert, summarization)
```

| Layer | Stack |
|---|---|
| **Backend** | Python 3.12 · FastAPI · SQLAlchemy 2.0 (async) · Alembic · ARQ · LangGraph · Pydantic v2 · uv |
| **Frontend** | Next.js 15 (App Router) · React 19 · TypeScript 5 · Tailwind CSS 4 · TanStack Query v5 · Zustand · shadcn/ui · Recharts |
| **Data** | PostgreSQL 16 + pgvector · Redis 7 |
| **LLM** | OpenAI — `gpt-5` (synthesis) · `gpt-5-mini` (extraction / rerank / classification / summarization) · `text-embedding-3-small` |
| **Ops** | Docker Compose · Prometheus · Grafana · Langfuse (optional) · GitHub Actions · `just` |

---

## Quickstart

**Prerequisites:** Docker + Docker Compose v2, [`just`](https://github.com/casey/just), and an OpenAI API key.

```sh
git clone <repo> pathword && cd pathword
cp .env.example .env
#   edit .env: set OPENAI_API_KEY, a JWT_SECRET of >= 32 chars,
#   and REDIS_PASSWORD (the REDIS_URL must embed the same value).

just demo
```

`just demo` cold-starts the whole stack in one command: build → up → migrate → seed
the demo users/competitors → ingest the synthetic corpus (the slow step — real OpenAI
calls). When it finishes:

| Service | URL |
|---|---|
| **App** | http://localhost:3000 |
| **API docs (Swagger)** | http://localhost:8000/api/v1/docs |
| **Health** | http://localhost:8000/api/v1/health |

The hourly trend and daily briefing crons populate the rest over time; trigger them now
with `just trigger-jobs` or the admin **Settings** panel.

### Demo users

All four roles share the password **`Pathword!Demo1`**:

| Email | Role | Lands on |
|---|---|---|
| `admin@pathword.local` | admin | `/dashboard` (+ ingestion / LLM-cost / audit panels) |
| `analyst@pathword.local` | analyst | `/dashboard` |
| `pm@pathword.local` | product_manager | `/dashboard` |
| `exec@pathword.local` | executive | `/briefings` |

> Sign in as **admin** for the fullest view — it's the only role that sees the Settings
> admin panels on top of every dashboard, trend, insight, alert, and briefing.

### Optional: observability profile

```sh
just observability   # Prometheus :9090 · Grafana :3002 (admin / admin)
```

Grafana auto-loads the **"Pathword Overview"** dashboard with the Prometheus datasource
pre-wired.

---

## Development

The backend runs in Docker, but the inner loops run on the host.

**Backend** (from `backend/`, needs [`uv`](https://docs.astral.sh/uv/)):

```sh
uv run ruff format . && uv run ruff check . && uv run mypy app && uv run pytest
```

After a backend code change, rebuild the running containers:

```sh
docker compose -f infra/docker-compose.yml up -d --build backend worker
```

**Frontend** (from `frontend/`, needs `pnpm` via `corepack enable`):

```sh
pnpm run typecheck && pnpm run lint && pnpm run build
pnpm generate:api    # regenerate src/types/api.ts from the live OpenAPI after schema changes
pnpm test:e2e        # Playwright smoke against the live stack (port 3100)
```

> A plain `docker compose up` reuses the existing image; rebuild the frontend with
> `docker compose -f infra/docker-compose.yml up -d --build frontend` (or `just demo`)
> after any frontend change.

**Confidence checks:** `just check-secrets` · `just load-smoke` · `just eval-quick` / `eval-full`.

### `just` recipes

| Recipe | Purpose |
|---|---|
| `demo` | Cold-start the full stack end to end |
| `up` / `up-prod` / `down` | Start (dev / prod) / stop |
| `migrate` / `seed` / `ingest` | Schema / demo data / corpus |
| `observability` | Prometheus + Grafana |
| `trigger-jobs` / `populate` | Run briefing/trend crons / backfill intelligence |
| `test` / `eval-quick` / `eval-full` | Tests / eval gates |
| `check-secrets` / `load-smoke` | Secret scan / load smoke |
| `psql` / `logs` / `reset-db` | DB shell / logs / reset |

---

## Security

A local single-tenant deployment, but every control is designed as the production
control (nothing to retrofit when real sources arrive):

- **Auth** — bcrypt (cost 12), HS256 JWTs; the access token is held in memory by the SPA
  and the refresh token rides an httpOnly `Secure; SameSite=Strict` cookie. Refresh
  **rotates** and denylists the consumed token; replaying it is treated as theft and
  revokes the session. The API refuses to boot with a `JWT_SECRET` shorter than 32 chars.
- **RBAC** — a single `require_roles` dependency on every route, documented in
  [`docs/rbac-matrix.md`](docs/rbac-matrix.md) and asserted by a parametrized
  `test_rbac.py` (the docs and the test cannot drift).
- **Audit trail** — an append-only `audit_log` records logins, alert/rule changes,
  ingestion triggers, briefing/insight requests, chat-session lifecycle, and logout.
- **CI** — a secret scanner, `pip-audit`, and `pnpm audit` run on every PR.

All secrets come from `.env` (git-ignored) or Docker secrets — never from committed files.

---

## Testing & CI

- **Backend** — ruff (format + lint), mypy (strict), and a full pytest suite (unit +
  integration over a throwaway `pathword_test` DB; the live-OpenAI eval suite is
  deselected by default).
- **Frontend** — `tsc`, ESLint, `next build`, and a Playwright smoke suite driven against
  the live stack.
- **Eval gates** ([`.github/workflows/eval.yml`](.github/workflows/eval.yml)) —
  `eval-quick` (deterministic extraction) on PRs touching prompt/agent/retrieval code;
  `eval-full` (the LLM-judged RAG eval) weekly.

---

## Documentation

| Doc | What |
|---|---|
| [`docs/onboarding.md`](docs/onboarding.md) | Clean machine → running stack in under an hour |
| [`docs/runbook.md`](docs/runbook.md) | Start/stop, observability, and failure modes |
| [`docs/demo-script.md`](docs/demo-script.md) | Stakeholder walkthrough |
| [`docs/rbac-matrix.md`](docs/rbac-matrix.md) | The role × endpoint authorization grid |
| [`docs/superpowers/plans/2026-06-10-market-intelligence-platform-mvp.md`](docs/superpowers/plans/2026-06-10-market-intelligence-platform-mvp.md) | The authoritative architecture, data model, API design, and roadmap |

---

## Project structure

```
pathword/
├── backend/      FastAPI API, ARQ worker, LangGraph agents, LLM provider
├── frontend/     Next.js 15 App Router SPA
├── data/mock/    158 synthetic documents + ground-truth labels
├── infra/        Docker Compose, Prometheus/Grafana provisioning
├── scripts/      seed, ingest, eval, load smoke, secret scan
├── docs/         onboarding, runbook, demo script, RBAC matrix, plan
└── justfile      the single task runner
```

---

## Notes

The corpus in `data/mock/` is entirely synthetic (`is_synthetic = true`); real
competitor names appear only as labels on clearly fictional content. Per OpenAI's API
policy, inputs/outputs are not used for model training — but as the only external
dependency, the OpenAI API is where the (synthetic) text is processed.
