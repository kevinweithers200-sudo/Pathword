# Pathword — Stakeholder Demo Script

A ~10-minute walkthrough of the platform end to end. Assumes the stack is up
(`just demo`) and, for the observability beat, `just observability`. Log in at
http://localhost:3000 (demo password **`Pathword!Demo1`**).

## 0. One-command start (off-screen or sped up)

> "The entire platform — API, worker, RAG, agents, UI, and a 150-document synthetic
> corpus — comes up with a single command."

```bash
just demo
```

Show the timer; open `http://localhost:8000/api/v1/health` → `status: ok`.

## 1. The analyst dashboard (login + role landing)

Log in as **analyst@pathword.local**. Land on `/dashboard`.

> "Roles route to the right home — analysts to the operational dashboard, executives
> straight to their briefing. The dashboard surfaces open alerts, active trends, the
> latest briefing, and a live event timeline over the tracked competitors."

## 2. The intelligence feed + document provenance

Go to **Feed**. Apply the `earnings_call` document-type filter.

> "Every artifact is filterable by type, competitor, and topic. The corpus is
> synthetic, but the pipeline is the production one."

Open a document. Show the rendered markdown body, the **Synthetic demo data** badge,
and the **Entities / Topics / Events** sidebar tabs.

> "Each document carries the entities, topics, and events the ingestion agents
> extracted — the same provenance a real-data deployment would show."

## 3. A competitor profile

Go to **Competitors → (pick one, e.g. Adyen)**.

> "Per-competitor: the event timeline, the topic mix, and recent activity — the
> analyst's single pane on one rival."

## 4. Grounded RAG chat (the headline)

Go to **Chat**. Ask: *"What fraud-detection product did Marqeta launch?"*

> "This streams a token-by-token answer from the research agent. Critically, every
> claim is **cited** — and citations are verified against the source chunks before the
> answer ships. Click a citation to jump to the exact supporting document."

Click a citation chip → the source panel opens on the cited document.

## 5. On-demand intelligence (admin/analyst levers)

- **Briefings:** as an analyst, **Settings** (or the briefings view) → regenerate today's
  briefing. `POST /api/v1/briefings` → `202` and the worker recomposes all three persona
  variants. *(executive/product_manager are read-only here — 403.)*
- **Insights:** request an impact assessment for an event (`POST /api/v1/insights` → `202`);
  poll the insights panel until the agent's cited assessment appears.

## 6. Admin: operations, cost, and the audit trail

Log in as **admin@pathword.local** → **Settings**.

- **Ingestion:** trigger a run and watch it progress (`/admin/ingestion/runs`).
- **LLM cost:** the usage panel — total OpenAI spend for the whole corpus + briefings,
  broken down by agent and model (`/admin/llm-usage`).
- **Audit trail:** `GET /api/v1/admin/audit-log` (or `just psql`):

  ```sql
  SELECT action, resource_type, created_at FROM audit_log ORDER BY created_at DESC LIMIT 10;
  ```

  > "Every security-relevant action the demo just performed — logins, the briefing
  > regeneration, the insight request, the ingestion trigger — is recorded, append-only."

## 7. Observability (if `just observability` is up)

- **Grafana** http://localhost:3002 (admin/admin) → **Pathword Overview**: API
  rate + p95, ingestion throughput, ARQ queue depth, **LLM cost by agent**.
- **Prometheus** http://localhost:9090 → Status → Targets: backend + worker both `up`.

> "The same dashboards a real deployment runs — nothing here is a stopgap."

## 8. Close — security posture

> "Server-side RBAC on every endpoint (a parametrized matrix test proves it), an
> append-only audit trail, refresh-token rotation with reuse detection, login rate
> limiting, and a secret-scan CI gate. The controls are the production controls — when
> real sources arrive, nothing has to be retrofitted."

---

**Reset between demos:** `just reset-db` (re-seed) then re-run the briefing/insight beats,
or just re-`just demo` on a clean machine.
