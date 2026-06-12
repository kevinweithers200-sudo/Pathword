# Pathword — Operations Runbook

Operating the local stack: start/stop, and the handful of failure modes worth
knowing. Everything is local Docker Compose with synthetic data; there is no cloud
and no real customer data to protect.

## Start / stop

```bash
just up-prod     # build + start the full prod stack (postgres, redis, backend, worker, frontend)
just down        # stop everything
just demo        # cold start end-to-end: up-prod + migrate + seed + ingest
just observability   # add Prometheus (:9090) + Grafana (:3002, admin/admin)
just reset-db    # DESTRUCTIVE: drop volumes, re-up, migrate, seed (dev override stack)
```

Raw compose if you need it: `docker compose -f infra/docker-compose.yml <cmd>`.

Health: `curl localhost:8000/api/v1/health` → `status: ok` when DB + Redis are up and
migrations are current; `503` (and a `health.degraded` log) otherwise.

## Observability quick reference

- **Backend metrics:** `GET /metrics` — request rate/latency, `pathword_documents{status}`,
  `pathword_llm_cost_usd_total{agent}` (sourced from `llm_calls`, the cost system of record).
- **Worker metrics:** `:9191/metrics` — `pathword_arq_queue_depth`,
  `pathword_ingestion_documents_total{result}`, `pathword_ingestion_document_duration_seconds`,
  `pathword_cron_last_success_timestamp{job}`.
- **Grafana:** "Pathword Overview" dashboard (auto-provisioned).
- **Cost/usage:** the admin **Settings** panel → `GET /api/v1/admin/llm-usage` (by agent/model/day).
- **Audit trail:** `GET /api/v1/admin/audit-log` (admin only; logins, alert/rule changes,
  ingestion triggers, briefing/insight requests, chat session create/delete, logout).

## Failure modes

### Stuck `processing` / `pending` documents

A run lives in `ingestion_runs` (`running → completed | failed`). Each document is
`pending → processing → processed | failed`. The per-document job has a **soft-timeout
self-heal** (CRITICAL C1): a document that overruns its budget is marked `failed` with a
timeout note and still advances the run's counters, so a slow doc never strands a run in
`running`.

Inspect:

```bash
just psql
SELECT status, count(*) FROM documents GROUP BY status;
SELECT id, status, docs_discovered, docs_ingested, docs_failed, updated_at
  FROM ingestion_runs ORDER BY created_at DESC LIMIT 5;
```

A run whose `updated_at` is stale and `docs_ingested + docs_failed < docs_discovered`
is genuinely stuck (rare). Re-ingest is safe — dedupe is on `documents.content_hash`, so
re-running skips already-ingested docs. Re-trigger via the admin **Settings** panel
(`POST /api/v1/admin/ingestion/runs`) or `just ingest`.

### ARQ backlog

Symptom: `pathword_arq_queue_depth` climbing on `:9191`, or the UI slow to reflect new
data. The worker processes up to `max_jobs` concurrently. Check:

```bash
just logs worker
```

A large one-off backlog (e.g. a full re-ingest of 150 docs) drains on its own. If the
worker is wedged, restart it: `docker compose -f infra/docker-compose.yml restart worker`.

### OpenAI 429 storms

Transient 429/5xx/timeouts are retried with exponential backoff + jitter inside each
graph node (`retry_with_backoff`, 3 attempts). Exhausted retries surface as a clean
`failed` document (ingestion) or a `503 LLM_UNAVAILABLE` (interactive search/chat) — the
client should retry. If a sustained storm degrades a whole run, the affected docs land
`failed` with the error on `ingestion_runs.stats.failed_docs`; re-ingest after the storm
passes. Watch spend against the NFR-7 ceilings via `GET /api/v1/admin/llm-usage`.

### Checkpointer cleanup

Chat multi-turn state lives in the LangGraph Postgres checkpointer. Deleting a chat
session (`DELETE /api/v1/chat/sessions/{id}`) removes its rows immediately; the orphaned
checkpointer thread is reaped by the `prune_orphaned_checkpoints` cron. The process shares
**one** `AsyncPostgresSaver` connection (serialized by an internal lock) — safe under
concurrency but a single point of contention; a pooled saver is a tracked hardening
follow-up (it does not affect correctness).

### Auth / session issues

- **API refuses to boot:** `JWT_SECRET` shorter than 32 chars — set a strong one in `.env`.
- **`429 AUTH_RATE_LIMITED` on login:** 6 failed logins from one IP within 5 minutes; wait
  for the window to clear (or a successful login resets it).
- **Everyone bounced to /login after a deploy:** rotating `JWT_SECRET` invalidates all
  sessions by design — users simply log in again.
- **A user reports "session revoked":** they hit the refresh-token-reuse theft response
  (their refresh tokens were revoked); a fresh login recovers immediately.

## Data & secrets

- All data is synthetic (`is_synthetic = true`); there is nothing sensitive to back up.
- Secrets come only from `.env` (git-ignored) or Docker secrets. `just check-secrets` (and
  the CI `security` job) fail if a real secret is committed. Rotate per the §13.3.3
  inventory: replace in `.env`, `docker compose up -d <service>`.
