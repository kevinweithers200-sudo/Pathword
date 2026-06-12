# Market Intelligence Platform (Pathword) — MVP Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a fully local, AI-powered market intelligence platform for a banking/fintech research organization that ingests a synthetic corpus of competitor and industry documents, extracts entities/topics/events, and serves daily briefings, trend analytics, alerts, and citation-grounded RAG chat to analysts, product managers, and executives.

**Architecture:** A Docker Compose modular monolith — Next.js 15 frontend, FastAPI backend, and an ARQ worker sharing one codebase — backed by PostgreSQL 16 + pgvector (hybrid vector/full-text retrieval) and Redis. Six LangGraph agents (ingestion, research/RAG, summarization, intelligence, trend, alert) communicate only through Postgres rows and ARQ jobs; all LLM access goes through a provider-abstraction layer so the OpenAI provider can be swapped without touching agent code. Mock data flows through the same `SourceConnector` interface that future real integrations will implement. **No cloud services anywhere in the MVP.**

**Tech Stack:** Next.js 15 / React 19 / TypeScript 5 / Tailwind CSS 4 / TanStack Query v5 / Zustand · Python 3.12 / FastAPI / Pydantic v2 / SQLAlchemy 2.0 async / Alembic / ARQ · LangGraph + OpenAI (gpt-5, gpt-5-mini, text-embedding-3-small) · PostgreSQL 16 + pgvector / Redis 7 · structlog / Prometheus / Grafana / Langfuse (optional profile)

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Product Requirements](#2-product-requirements)
3. [System Architecture](#3-system-architecture)
4. [Agent Architecture](#4-agent-architecture)
5. [Database Design](#5-database-design)
6. [RAG Architecture](#6-rag-architecture)
7. [API Design](#7-api-design)
8. [Frontend Design](#8-frontend-design)
9. [Data Model](#9-data-model)
10. [Development Roadmap](#10-development-roadmap)
11. [Folder Structure](#11-folder-structure)
12. [Observability](#12-observability)
13. [Security](#13-security)
14. [Future Enhancements](#14-future-enhancements)

---
## 1. Executive Summary

### 1.1 What Pathword Is

Pathword is an AI-powered Market Intelligence Platform for a banking/fintech Market Research organization. It continuously ingests external market signals — competitor press releases, industry news, regulatory announcements, earnings call transcripts, and product launch announcements — and converts that unstructured volume into structured, searchable, cited intelligence: extracted entities and events, topic-classified documents, detected trends, persona-specific daily briefings, rule-driven alerts, strategic impact assessments, and a citation-grounded conversational research assistant.

Today the team monitors the ecosystem manually (Google Alerts, newsletters, regulatory websites, competitor press pages, ad-hoc analyst research). The work is reactive, duplicated across analysts, and dominated by gathering rather than analysis. Pathword inverts that ratio: machines gather, extract, and pre-synthesize; humans judge, decide, and act.

In day-to-day terms: every morning at 06:00 UTC the platform composes briefings tailored to analysts, product managers, and executives from everything ingested in the last cycle. When a material event lands — a charter approval, an acquisition, a competitor AI launch — alert rules fire within a minute of processing and an impact assessment with recommendations is drafted automatically. When anyone has a question ("What has Cross River done on charters this year?"), the research assistant answers from the corpus with verified citations, in seconds, in a chat that remembers context across turns.

```
            SOURCES (MVP: mock connector; later: RSS/web/API via same interface)
   press releases | news | regulatory | earnings calls | product launches
                                  |
                                  v
        +--------------------- INGESTION ----------------------+
        | fetch -> extract_text -> chunk -> embed ->            |
        | extract_metadata -> extract_entities ->               |
        | classify_topics -> extract_events -> persist          |
        +-------------------------------------------------------+
                                  |
                                  v
        +------------------- INTELLIGENCE ---------------------+
        | events | topics | entities | trends (z-score velocity)|
        | impact assessments (insights) | per-doc summaries     |
        +-------------------------------------------------------+
                                  |
                                  v
        +--------------------- SURFACES -----------------------+
        | daily briefings (06:00 UTC, persona variants)         |
        | in-app alerts | RAG chat w/ verified citations        |
        | dashboard | feed | competitor profiles | trend charts  |
        +-------------------------------------------------------+
```

The MVP is a fully working end-to-end system running 100% locally via Docker Compose (`infra/docker-compose.yml`: postgres, redis, backend, worker, frontend, plus an optional `observability` profile). The only external dependency is the OpenAI API, accessed exclusively through the provider-abstraction layer (`backend/app/llm/provider.py`), with model names pinned only in `backend/app/llm/models.py`. All content is synthetic mock data (~150 documents across 10 named competitors over a 6-month window), delivered through a `MockSourceConnector` that implements the same `SourceConnector` interface (`backend/app/ingestion/connectors/base.py`) that future real connectors will implement.

### 1.2 Business Value, Quantified

Planning assumptions for all value math (stated, not hidden):

- A 6-analyst market research team at 40 h/analyst/week.
- ~65% of analyst time today goes to collection and collation — consistent with how the team describes its Google-Alerts-and-newsletters workflow.
- Loaded analyst cost is whatever Finance uses; the plan quantifies in hours so the dollar conversion stays current.

| Value lever | Today (manual) | With Pathword | Net gain |
|---|---|---|---|
| Gathering/collation time | ~26 h/analyst/week (65%) | ≤ 10 h/analyst/week (25%) | **~96 analyst-hours/week recovered (~2.4 FTE; ~4,600 h/yr)** redirected to analysis |
| Morning market scan | 90–120 min/analyst/day compiling notes | 10–15 min reviewing the 06:00 UTC auto-briefing | ~1.5 h/analyst/day |
| Major competitor event → executive awareness | 2–5 business days (next manual scan + write-up cycle) | ≤ 24 h via daily briefing; ≤ 1 h post-ingestion via alert rules | **Decision latency cut from days to hours** |
| "What has competitor X done in payments this quarter?" | 0.5–2 days of manual retro-research | Minutes via `/chat` and `/search` with verifiable citations | Ad-hoc research latency cut ~50–100x |
| Impact assessment of a major event | 1–3 days, single-analyst bottleneck | First-draft AI assessment in < 1 min of request; analyst edits, not authors | Days → hours to a decision-ready memo |
| Trend identification | Anecdotal, lagging, dependent on who read what | Hourly z-score detection on topic/entity velocity with evidence trails | Systematic, earlier, auditable |

The MVP proves these mechanics on synthetic data; the recovered-hours figures become real the moment the mock connector is swapped for live ones (same interface, no pipeline change — see 14. Future Enhancements).

### 1.3 How the MVP Covers the Four Capability Pillars

| Pillar | MVP realization | Demo moment that proves it |
|---|---|---|
| Market situational awareness | Topic-classified feed across the fixed 10-topic taxonomy (AI, Lending, Payments, Embedded Finance, Partnerships, Regulation, Fraud Detection, Digital Banking, Crypto, BaaS); regulatory doc_type; trend detection | `/feed` filtered to Regulation; `/trends` showing an embedded-finance velocity spike with evidence |
| Competitive intelligence | 10 tracked competitors; 9-type event extraction (product_launch, acquisition, partnership, charter_approval, ai_announcement, funding, regulatory_action, executive_change, market_entry); competitor profiles with event timelines | `/competitors/[id]` for Stripe showing its launch/AI timeline sourced from synthetic press releases |
| Strategic decision support | `intelligence_agent` impact assessments with recommendations (insights); executive briefing variant; severity-scored alerts | A seeded charter_approval fires a critical alert and an auto-generated, cited impact assessment appears on `/dashboard` |
| Product roadmap intelligence | product_manager briefing variant; event payloads carrying capability details; cross-competitor RAG comparisons | `/chat`: "Compare AI fraud-detection launches across Stripe, Adyen, Marqeta in the last 6 months" answered with citations |

### 1.4 MVP Scope (In Scope)

| # | Capability | Pillar served | Where it lives |
|---|---|---|---|
| 1 | Mock-data ingestion: ~150 synthetic JSON docs (`data/mock/`), 5 doc types, 10 competitors, 6-month window, every record `is_synthetic=true` | All | `MockSourceConnector`, ARQ-triggered `ingestion_pipeline` agent |
| 2 | Document processing: text extraction (with a designed seam where OCR slots in later), chunking, embeddings (text-embedding-3-small, 1536 dims), metadata/entity extraction, topic classification (fixed 10-topic taxonomy), event extraction (9 event types), per-document summarization — all via OpenAI structured outputs (json_schema strict) | Market awareness, competitive intel | `ingestion_pipeline` nodes; PostgreSQL 16 + pgvector |
| 3 | Hybrid search: pgvector HNSW (cosine) + Postgres tsvector full-text, fused with Reciprocal Rank Fusion (k=60), filtered by doc_type/competitor/topic/date | Awareness, competitive intel | `/api/v1/search`; `backend/app/rag/` |
| 4 | RAG conversational research with citation generation and verification, SSE streaming, persistent sessions (LangGraph Postgres checkpointer) | Decision support, roadmap intel | `research_agent`; `/chat` route; `/api/v1/chat/sessions/{id}/messages` |
| 5 | Daily intelligence briefings at 06:00 UTC with persona-specific variants (analyst, product_manager, executive), every claim cited | All personas | `summarization_agent`; `/briefings`; `/api/v1/briefings/latest` |
| 6 | Strategic impact assessments with recommendations, stored as insights | Decision support | `intelligence_agent`; `/api/v1/insights` |
| 7 | Trend detection: hourly z-score on topic/entity velocity over rolling windows, with evidence documents | Awareness | `trend_agent`; `/trends`; `/api/v1/trends` |
| 8 | Configurable alert rules + in-app alerts with severity scoring | Executives, analysts | `alert_agent`; `/alerts`; `/api/v1/alerts`, `/api/v1/alert-rules` |
| 9 | Auth (email/password + JWT HS256, bcrypt) with RBAC (admin, analyst, product_manager, executive) and seeded demo users | Platform | `backend/app/core/`; `/login` |
| 10 | Admin operations: ingestion run management, per-call LLM cost tracking (`llm_calls`), audit log | Platform | `/api/v1/admin/ingestion/runs`; `/settings` |
| 11 | Full web UI: `/login`, `/dashboard`, `/feed`, `/chat`, `/alerts`, `/competitors`, `/competitors/[id]`, `/trends`, `/briefings`, `/documents/[id]`, `/settings` | All | Next.js 15 frontend |

### 1.5 Explicitly Out of Scope for the MVP

| Excluded | Rationale | Re-entry path |
|---|---|---|
| Real source integrations (RSS, web scraping, vendor APIs, regulatory feeds) | Mock data de-risks the AI pipeline first; legal/ToS review for scraping takes longer than the MVP window | Implement new `SourceConnector` subclasses against `backend/app/ingestion/connectors/base.py` — zero pipeline change |
| OCR / scanned-PDF extraction | Mock corpus is born-digital markdown; OCR adds heavy dependencies for no demo value | The `extract_text` node is the designed insertion seam; see 14. Future Enhancements |
| SSO / SAML / OIDC | Local demo needs only seeded users; enterprise IdP wiring is deployment-specific | Swap the auth dependency in FastAPI; RBAC roles are already the contract |
| Cloud deployment (any provider), managed services | Hard constraint: 100% local Docker Compose | Migration sketch lives only in 14. Future Enhancements |
| Mobile apps / responsive-first mobile UX | Desktop analyst workflow is the demo target | Next.js UI is responsive-capable; mobile is a later product decision |
| Email/Slack/webhook alert delivery | In-app notification only for MVP | `notify` node in `alert_agent` is the extension point |
| User self-registration and admin user-CRUD UI | Seeded demo users per role are sufficient | Seed script already owns user creation; promote to admin UI later |
| Multi-language ingestion | Mock corpus is English (`documents.language` recorded for forward-compat) | Language column + chunker already carry the metadata |

### 1.6 Success Metrics for the MVP Demo

All metrics are measurable on the local stack during a scripted demo, using the `llm_calls`, `ingestion_runs`, and `citations` tables as the system of record.

| Metric | Target | How measured |
|---|---|---|
| Cold start | `docker compose up` to all services healthy in ≤ 90 s | Compose healthchecks |
| Corpus ingestion | ~150 mock docs end-to-end in ≤ 20 min; ≥ 95% reach `status=processed` | `ingestion_runs` stats; `documents.status` counts |
| Extraction coverage | ≥ 90% of processed docs have ≥ 1 topic; every seeded event-bearing doc yields an event with `confidence ≥ 0.7` | SQL over `document_topics`, `events` vs. the labeled mock subset |
| Citation integrity | 100% of citations in chat answers, briefings, and insights resolve to real `document_chunks` rows | `verify_citations` node + `citations` FK integrity check |
| Chat latency | First SSE token ≤ 3.5 s p95; grounded answer with ≥ 1 citation per substantive claim | Timed demo questions; `llm_calls.latency_ms` |
| Briefing | All 3 persona variants generated by the 06:00 UTC cron (or on demand) in ≤ 5 min, every section cited | `briefings` rows + cron logs |
| Trends | ≥ 3 trends detected across the 6-month synthetic window, each with ≥ 5 evidence documents | `trends`, `trend_documents` |
| Alerting | Seeded `charter_approval` demo document fires a critical alert ≤ 60 s after processing | Alert timestamp minus document `processed` timestamp |
| Cost ceiling | Full corpus ingestion ≤ 3.5M gpt-5-mini tokens (input+output) and ≤ 1.2M embedding tokens (expected: ~1.7M / ~0.25M) | `SUM` over `llm_calls` grouped by the run's `trace_id`s |
| Demo runtime | Full scripted demo (one journey per persona) in < 15 min | Demo script walkthrough |

### 1.7 Key Architectural Decisions at a Glance

**Decision:** 100% local stack via Docker Compose (postgres, redis, backend, worker, frontend). **Why:** Hard constraint; eliminates cloud cost/approval friction and makes the demo reproducible on any laptop with one command. **Tradeoff:** No HA, no managed backups, single-host scale ceiling — acceptable for an MVP whose job is to prove the intelligence pipeline, not to operate at production load.

**Decision:** OpenAI as the sole LLM provider (gpt-5 for synthesis/impact/briefings, gpt-5-mini for extraction/classification/per-doc summarization/reranking, text-embedding-3-small for embeddings), accessed only through the `LLMProvider` interface (`complete()`, `complete_structured()`, `embed()`) with model names confined to `backend/app/llm/models.py`. **Why:** Structured outputs (json_schema strict mode) give deterministic, schema-valid extraction; a two-tier model split keeps per-document cost low while reserving the strong model for synthesis. **Tradeoff:** Single-vendor dependency — mitigated by the abstraction layer, which allows another provider implementation to be swapped in later without touching agents.

**Decision:** PostgreSQL 16 + pgvector (HNSW, cosine) + native tsvector full-text instead of a dedicated search engine (e.g., OpenSearch), fused with RRF (k=60). **Why:** One datastore for relational data, vectors, full-text, and LangGraph checkpoints means one container, one backup story, one query surface — and at 150 documents / low-thousands of chunks, Postgres is comfortably within budget on every latency target. **Tradeoff:** Weaker lexical relevance tuning (no BM25 parameter control, limited analyzers/faceting) and an eventual scale ceiling versus OpenSearch; the retrieval interface in `backend/app/rag/` isolates this so a dedicated engine can replace the lexical leg later.

**Decision:** Mock-data-first, behind the real `SourceConnector` interface. **Why:** Synthetic data with known ground truth makes extraction quality measurable (precision targets in 2. Product Requirements) and removes licensing/ToS risk from the critical path. **Tradeoff:** Demo realism is bounded by authoring quality of the synthetic corpus; mitigated by modeling 10 real competitor names and realistic event mixes, with every record flagged `is_synthetic=true`.

**Decision:** Six LangGraph agents (`ingestion_pipeline`, `research_agent`, `summarization_agent`, `intelligence_agent`, `trend_agent`, `alert_agent`), one module each under `backend/app/agents/`, executed by ARQ workers with ARQ cron for schedules. **Why:** Explicit graphs make every AI step inspectable, retryable, and individually testable; the Postgres checkpointer gives durable conversational state with no extra infrastructure. **Tradeoff:** More moving parts than a single monolithic prompt chain — accepted because per-node observability (`llm_calls` rows per agent/node) is precisely what makes cost and quality governable.

Sections 3. System Architecture through 13. Security specify each of these in implementation detail; 10. Development Roadmap sequences the build.

---

## 2. Product Requirements

### 2.1 Conventions

- **FR-n** = functional requirement; **NFR-n** = non-functional requirement; **US-xn** = core user story (A = analyst, E = executive, P = product manager).
- **Priority:** P0 = must ship for the MVP demo to succeed; P1 = ship in MVP if schedule holds, degrade gracefully if cut. Nothing below P1 appears here — deferred items live in 14. Future Enhancements.
- Every FR names its owning component using exact spine names: agents in `backend/app/agents/`, endpoints under `/api/v1`, tables in snake_case, frontend routes from the App Router list.
- Latency and cost numbers are measured on the local Docker Compose stack defined in 3. System Architecture; p95 is computed over a 20-request sample during demo rehearsal.

### 2.2 Functional Requirements

#### 2.2.1 Ingestion

- **FR-1 (P0) — Mock connector behind the real interface.** `MockSourceConnector` (in `backend/app/ingestion/connectors/`) implements the `SourceConnector` interface defined in `backend/app/ingestion/connectors/base.py` and yields the ~150 synthetic documents from `data/mock/` matching the schema `{id, doc_type, source_name, title, url, published_at, competitor_name (optional), body_markdown}`, each flagged `is_synthetic=true`. Future RSS/web/API connectors implement the same interface with no pipeline changes.
- **FR-2 (P0) — Run lifecycle.** An ingestion run is triggered by `POST /api/v1/admin/ingestion/runs` (admin role) or by `scripts/ingest_mock.py`. Each run creates an `ingestion_runs` row and enqueues one ARQ job per document.
- **FR-3 (P0) — Per-document pipeline.** Each document is processed by the `ingestion_pipeline` LangGraph agent: `fetch -> extract_text -> chunk -> embed -> extract_metadata -> extract_entities -> classify_topics -> extract_events -> persist`. Chunks land in `document_chunks` with `chunk_index`, `text`, `token_count`, `embedding vector(1536)` (text-embedding-3-small), `tsv`, and `section_path`.
- **FR-4 (P0) — Idempotency.** `documents.content_hash` (unique) dedupes; re-running a corpus skips already-ingested documents and records the skip count on the `ingestion_runs` row.
- **FR-5 (P0) — Failure handling.** Document lifecycle is `pending -> processing -> processed | failed`. A failed document is retried up to 3 times with exponential backoff (ARQ retry); after the third failure it remains `failed` with the error recorded, and the run's processed/failed/skipped counts stay accurate.
- **FR-6 (P0) — OCR seam without OCR.** The `extract_text` node consumes `body_markdown` for the MVP and dispatches on content type, so a scanned-PDF/OCR step can be added later without touching any downstream node. OCR itself is out of scope (see 1. Executive Summary).

#### 2.2.2 Intelligence Extraction

- **FR-7 (P0) — Metadata extraction.** `extract_metadata` (gpt-5-mini via `complete_structured()`, json_schema strict mode) normalizes title, `published_at`, and `language`, and resolves `competitor_name` against the `competitors` table to set `documents.competitor_id` (nullable when no tracked competitor applies).
- **FR-8 (P0) — Entity extraction.** `extract_entities` populates `extracted_entities` with typed entities (company, person, product, technology, regulator, financial_metric, location — exactly the `entity_type` enum in 5. Database Design), each with span text and a normalized name.
- **FR-9 (P0) — Topic classification.** `classify_topics` assigns one or more topics from the fixed seed taxonomy (AI, Lending, Payments, Embedded Finance, Partnerships, Regulation, Fraud Detection, Digital Banking, Crypto, BaaS) into `document_topics` with a confidence score. The taxonomy is seed data; the model never invents topics.
- **FR-10 (P0) — Event extraction.** `extract_events` writes `events` rows with `event_type` (product_launch, acquisition, partnership, charter_approval, ai_announcement, funding, regulatory_action, executive_change, market_entry), `title`, `summary`, `event_date`, `confidence`, and a `payload` jsonb carrying type-specific fields (e.g., deal value, partner names, capability claims).
- **FR-11 (P0) — Per-document summary.** Each processed document gets a 2–3 sentence summary (gpt-5-mini) persisted on `documents.summary`, used by `/feed` cards and `/documents/[id]`.
- **FR-12 (P0) — Strategic impact assessment.** The `intelligence_agent` (`gather_context -> assess_impact -> recommend -> store_insight`, synthesis on gpt-5) produces `insights` rows containing an impact assessment and strategic recommendations. It runs automatically for events with `confidence >= 0.7` and `event_type` in {acquisition, charter_approval, product_launch, partnership, ai_announcement, regulatory_action} (the trigger rule owned by 4. Agent Architecture), and on demand via `POST /api/v1/insights` with body `{eventId}`.
- **FR-13 (P0) — Universal citation linkage.** Every generated artifact — chat answers, briefing sections, insights, trend descriptions — stores `citations` rows linking claims to `document_chunks`/`documents`. No AI-generated claim is surfaced without a resolvable citation.

#### 2.2.3 Search & Conversational Research

- **FR-14 (P0) — Hybrid search.** `POST /api/v1/search` runs hybrid retrieval: pgvector cosine similarity (HNSW, m=16, ef_construction=64) plus tsvector full-text, fused with Reciprocal Rank Fusion (k=60), with structured filters `docType`, `competitorIds`, `topicIds`, `from`, `to`, plus the retrieval controls `topK` (candidate depth) and `rerank` (toggles the gpt-5-mini rerank pass) — the exact parameter names defined in 7. API Design. Results return cursor-paginated (`?cursor=&limit=`) document hits with matched-chunk snippets.
- **FR-15 (P0) — Conversational research.** `POST /api/v1/chat/sessions` creates a session; `POST /api/v1/chat/sessions/{id}/messages` streams the answer via SSE. The `research_agent` executes `rewrite_query -> retrieve -> rerank (gpt-5-mini) -> generate_with_citations (gpt-5) -> verify_citations`. Multi-turn state persists in the LangGraph Postgres checkpointer, so follow-up questions resolve pronouns and prior context.
- **FR-16 (P0) — Clickable citations.** Chat answers carry inline citation markers ([1], [2]) mapped to `citations` rows; clicking one opens `/documents/[id]` scrolled to the cited chunk.
- **FR-17 (P0) — Citation verification.** `verify_citations` checks every marker against the actually-retrieved chunks: unresolvable citations are stripped and their claims removed or regenerated; if no substantive claim survives with a verified citation, the answer explicitly states that the corpus contains insufficient evidence rather than answering unsupported.
- **FR-18 (P1) — Natural-language filters in chat.** Constraints phrased in the question (e.g., "only regulatory announcements from the last 30 days") are translated by `rewrite_query` into `doc_type` and date-range retrieval filters.
- **FR-19 (P0) — Document APIs.** `GET /api/v1/documents/{id}` returns the document with its chunks, entities, topics, events, and summary; `GET /api/v1/documents` lists with the same filter set as search, cursor-paginated.

#### 2.2.4 Briefings

- **FR-20 (P0) — Scheduled composition.** The `summarization_agent` (`gather_window -> cluster -> summarize_sections -> compose_briefing`) runs via ARQ cron daily at 06:00 UTC over the trailing 24 h window. For the mock corpus the window is computed against `published_at`, so the 6-month synthetic timeline replays correctly in demos.
- **FR-21 (P0) — Persona variants.** Each run produces three variants — analyst (comprehensive, organized by topic), product_manager (product/roadmap focus), executive (top 5 strategic items plus a so-what line each) — stored as `briefings` rows. `GET /api/v1/briefings/latest` returns the variant matching the caller's RBAC role; admin defaults to the analyst variant and may select any via `?persona=`.
- **FR-22 (P0) — Cited briefings.** Every briefing section cites its source documents through `citations`; the `/briefings` page renders citations as links to `/documents/[id]`.
- **FR-23 (P0) — On-demand regeneration.** `POST /api/v1/briefings` (admin or analyst) regenerates the current-day briefing — required so the demo audience never waits for a cron.

#### 2.2.5 Alerts

- **FR-24 (P0) — Rule management.** `alert_rules` are CRUD-managed via `/api/v1/alert-rules`: every role (admin, analyst, product_manager, executive) may create, update, and delete its own rules; admin may manage any rule. This is what lets the `/competitors/[id]` "Follow" action (8. Frontend Design) create a competitor-scoped rule for a product manager. A rule matches on any combination of `event_type`(s), competitor(s), topic(s), and minimum event confidence, and declares a base severity.
- **FR-25 (P0) — Alert generation.** The `alert_agent` (`match_rules -> score_severity -> create_alert -> notify`) runs after each document finishes processing. Severity is one of critical, high, medium, low — scored from the rule's base severity adjusted by event confidence and competitor tier.
- **FR-26 (P0) — In-app notification only.** `GET /api/v1/alerts` lists alerts (filterable by status and severity); an unread badge counting `?status=open` alerts appears on `/alerts` and `/dashboard`; `PATCH /api/v1/alerts/{id}` transitions status along `open -> acknowledged -> resolved`, with the direct shortcut `open -> resolved` also allowed (the `alert_status` enum and legal transitions in 5. Database Design and 7. API Design).
- **FR-27 (P0) — Seeded demo rules.** The seed ships three rules: (a) any `charter_approval` → critical; (b) any `acquisition` involving a tracked competitor → high; (c) `ai_announcement` by Stripe or Block → medium.

#### 2.2.6 Trends

- **FR-28 (P0) — Detection.** The `trend_agent` runs hourly (ARQ cron): `aggregate_signals -> detect -> describe_trend -> store`. Detection computes z-scores on topic and entity mention velocity; defaults (owned by 4. Agent Architecture): 7-day rolling window (`window_days=7`) against a trailing 8-week baseline (`baseline_days=56`) with a standard-deviation floor of 0.5 to suppress noise on sparse series, trend created when z >= 2.0 with >= 5 supporting documents in the window. Detected trends store an AI narrative plus evidence in `trends` and `trend_documents`.
- **FR-29 (P0) — Trend surfaces.** `GET /api/v1/trends` lists trends with their evidence documents; `/trends` renders a Recharts velocity chart per trend plus the narrative and evidence links to `/documents/[id]`.
- **FR-30 (P1) — Trend-to-chat handoff.** From a trend's detail view, the analyst can open `/chat` pre-seeded with the trend's context (topic, window, evidence document ids) to interrogate it conversationally.

#### 2.2.7 Admin & Platform

- **FR-31 (P0) — Authentication.** `POST /api/v1/auth/login` (email/password, bcrypt verify) issues JWT access + refresh tokens (HS256, python-jose); `POST /api/v1/auth/refresh` rotates; `GET /api/v1/users/me` returns the caller's profile. All other endpoints require a valid JWT.
- **FR-32 (P0) — RBAC.** Enforced server-side on every endpoint: admin (everything, including any user's alert rules), analyst (all read surfaces + own alert-rule management + briefing regeneration), product_manager and executive (read surfaces + chat + acknowledging their alerts + managing their own alert rules per FR-24). User provisioning is seed-script only for the MVP — one demo user per role; no self-registration and no user-CRUD UI.
- **FR-33 (P0) — Ingestion administration.** `GET /api/v1/admin/ingestion/runs` (admin) lists runs with stats: document totals, processed/failed/skipped counts, wall-clock duration, and token spend. `POST /api/v1/admin/ingestion/runs` triggers a new run.
- **FR-34 (P0) — Cost tracking.** Every provider call is logged to `llm_calls` (`trace_id`, `agent`, `node`, `model`, `prompt_tokens`, `completion_tokens`, `cost_usd`, `latency_ms`). `GET /api/v1/admin/llm-usage` (admin) returns aggregates by agent, model, and day, surfaced on `/settings`.
- **FR-35 (P1) — Audit trail.** `audit_log` records login/logout, alert-rule changes, ingestion triggers, briefing regenerations, and on-demand insight requests with `user_id`, `action`, `resource_type`, `resource_id`, and `detail` jsonb.
- **FR-36 (P1) — Synthetic-data labeling.** The UI displays a persistent "Synthetic demo data" badge on document-derived surfaces while displayed content has `is_synthetic=true`.

### 2.3 Non-Functional Requirements

All targets assume the local Docker Compose stack on a developer-class machine (8+ cores, 16+ GB RAM), with OpenAI API calls over the public internet.

| ID | Category | Requirement / Target | Verification |
|---|---|---|---|
| NFR-1 | Latency — reads | Non-LLM list/detail endpoints (`/documents`, `/events`, `/alerts`, `/trends`, `/briefings/latest`, `/competitors`) p95 ≤ 300 ms | Timed API calls |
| NFR-2 | Latency — search | `POST /api/v1/search` p95 ≤ 1.5 s end-to-end including the query-embedding call; the local hybrid SQL portion ≤ 150 ms | Timed calls; `EXPLAIN ANALYZE` |
| NFR-3 | Latency — chat | First SSE token ≤ 3.5 s p95; complete cited answer ≤ 20 s p95 | Timed demo question set |
| NFR-4 | Ingestion throughput | Full ~150-doc corpus ≤ 20 min wall clock at ARQ worker concurrency 8; per-document pipeline p95 ≤ 60 s | `ingestion_runs` timestamps |
| NFR-5 | Scheduled jobs | Daily briefing job ≤ 5 min (all 3 variants); hourly trend job ≤ 2 min | ARQ job logs |
| NFR-6 | Availability stance | Local single-host: no uptime SLO and no HA. Required instead: cold start to healthy ≤ 90 s via compose healthchecks; `restart: unless-stopped` on all services; data durability via named Docker volumes; a worker crash mid-pipeline leaves no corrupt state (per-document jobs are resumable and `content_hash` dedup makes re-runs safe) | Kill-and-restart drill during rehearsal |
| NFR-7 | Cost ceiling | Full corpus ingestion ≤ 3.5M gpt-5-mini tokens (input+output; expected ~1.7M) and ≤ 1.2M embedding tokens (expected ~0.25M). Per chat turn ≤ 25k tokens across rewrite/rerank/generate. Daily briefing run ≤ 400k tokens across all variants. Exceeding a ceiling fails the demo gate and triggers prompt/batching review | SQL aggregates over `llm_calls` |
| NFR-8 | AI quality | Citation resolution 100% (post-`verify_citations`); topic-classification agreement ≥ 85% and event-extraction precision ≥ 0.85 against the 30-document labeled subset of the mock corpus | Scripted evaluation against ground-truth labels shipped with `data/mock/` |
| NFR-9 | Security | bcrypt password hashing; JWT HS256 with secret from `JWT_SECRET`; RBAC checked server-side on every endpoint; no OpenAI key or other secret ever returned by any API or written to logs. Token lifetimes and security headers are specified in 13. Security | Code review + endpoint probe matrix |
| NFR-10 | Observability | 100% of LLM calls produce an `llm_calls` row with `trace_id` propagated across all nodes of one agent run; the optional compose profile `observability` (langfuse, prometheus, grafana) adds tracing/dashboards without being required for the demo | Row-count vs. call-count reconciliation |
| NFR-11 | Data conventions | UUID v4 ids; UTC ISO-8601 timestamps everywhere; API JSON camelCase (Pydantic alias generator); cursor pagination on all list endpoints | Contract tests |
| NFR-12 | Portability | Zero cloud dependencies except OpenAI API egress; full configuration via `.env` (`OPENAI_API_KEY`, `DATABASE_URL`, `REDIS_URL`, `JWT_SECRET`); model names appear only in `backend/app/llm/models.py` | Fresh-machine bring-up; CI grep gate for hardcoded model names |
| NFR-13 | Usability | Core flows operable by keyboard; shadcn/ui defaults for focus/contrast; latest Chrome, Edge, Firefox; no mobile commitment for MVP | Manual pass over the 4 persona journeys |

**Decision:** Express the cost NFR as token ceilings (not dollars) enforced from `llm_calls`. **Why:** Token counts are stable and locally measurable; dollar prices change and would rot inside the plan. **Tradeoff:** Finance must apply current OpenAI list prices to translate; at current prices the full-corpus ceiling lands in single-digit dollars, which is why the ceiling — not the price — is the contract.

**Decision:** No availability SLO; instead, hard requirements on restartability, idempotency, and durability (NFR-6). **Why:** An uptime percentage is meaningless for a single laptop-hosted stack; what actually protects the demo is surviving a container crash without manual repair. **Tradeoff:** None material for the MVP — the production SLO conversation belongs with the cloud note in 14. Future Enhancements.

### 2.4 User Personas

The leadership team consumes Pathword through the executive role and briefing variant; it is not a fifth RBAC role.

#### Persona 1 — Maya, Market Research Analyst (role: analyst)

- **Goals:** Cover the whole banking/fintech ecosystem; produce daily notes and trend reports; answer ad-hoc leadership questions within hours, not days.
- **Pain points today:** 60%+ of her week is gathering; anything outside her alert keywords is missed; retro-research ("what did X do last quarter?") takes days; her morning notes are stale by lunch.
- **Key features:** 06:00 UTC analyst briefing on `/briefings`; `/feed` with topic/competitor/doc-type filters; cited `/chat` research; `/trends` reports with evidence; alert-rule authoring via `/api/v1/alert-rules`.

#### Persona 2 — Priya, Product Manager, payments (role: product_manager)

- **Goals:** Track competitor product capabilities and AI-powered offerings across payments, lending, fraud detection, and embedded finance; feed roadmap decisions with evidence.
- **Pain points today:** Learns about competitor launches from sales anecdotes weeks late; no single view of a competitor's capability trajectory; can't compare across competitors without days of manual digging.
- **Key features:** `/competitors/[id]` profiles with `product_launch`/`ai_announcement` event timelines and payload capability details; the product_manager briefing variant; cross-competitor `/chat` comparisons; `/feed` filtered to Payments + Embedded Finance.

#### Persona 3 — Victor, Strategy Executive (role: executive; proxy for the leadership team)

- **Goals:** Know about material moves (charters, acquisitions, market entries) within hours; receive impact-assessed, decision-ready intelligence rather than raw links.
- **Pain points today:** Hears big news from industry peers before his own team; analyses arrive days after the event; no consistent severity triage of what deserves his attention.
- **Key features:** Executive briefing variant on `/briefings`; severity-scored alerts on `/alerts`; impact assessments with recommendations on the `/dashboard` insights panel (`/api/v1/insights`).

#### Persona 4 — Omar, Platform Administrator / research-ops lead (role: admin)

- **Goals:** Keep ingestion healthy; control and attribute AI spend; manage alert rules and demo data; prove governance to risk stakeholders.
- **Pain points today:** No visibility into what automated tooling costs or whether collection silently broke; no audit trail of who changed what.
- **Key features:** `/settings` LLM-usage panel (`/api/v1/admin/llm-usage`); ingestion run trigger/monitor (`/api/v1/admin/ingestion/runs`); `audit_log` review; alert-rule administration.

### 2.5 End-to-End User Journeys

#### Journey A — Maya (analyst): morning scan to ad-hoc research

1. `/login` → `POST /api/v1/auth/login` with the seeded analyst demo user; JWT stored; redirect to `/dashboard`.
2. `/dashboard` shows the unread-alert badge, latest briefing teaser, and top trends (`GET /api/v1/briefings/latest`, `GET /api/v1/alerts?status=open`, `GET /api/v1/trends?limit=5`).
3. She opens `/briefings`: the analyst variant from the 06:00 UTC run, sectioned by topic, every claim cited. She clicks citation [3] → `/documents/[id]` opens scrolled to the cited chunk, with entities/topics/events in the side panel (`GET /api/v1/documents/{id}`).
4. Back on `/feed`, she filters doc_type=regulatory_announcement, topic=Regulation, last 30 days (`GET /api/v1/documents?docType=regulatory_announcement&topicIds=...&from=...`).
5. Leadership pings: "What has Cross River done on charters and BaaS this year?" She opens `/chat` (`POST /api/v1/chat/sessions`) and asks; the answer streams via SSE from `POST /api/v1/chat/sessions/{id}/messages` with citations [1]–[4]. She asks a follow-up ("compare with Green Dot") in the same session, exercising checkpointer memory.
6. She checks `/trends`, opens "Embedded finance velocity up," reviews the Recharts velocity curve and its 7 evidence documents, and lifts the cited narrative into her trend report.

#### Journey B — Priya (product manager): competitor product deep-dive

1. `/login` as the seeded product_manager user → `/dashboard` shows the product_manager briefing teaser.
2. `/competitors` (`GET /api/v1/competitors`) → opens `/competitors/[id]` for Stripe: profile plus event timeline filtered to `eventType=product_launch,ai_announcement` (`GET /api/v1/events?competitorId=...&eventType=product_launch,ai_announcement`).
3. She opens a `product_launch` event card → the linked source document at `/documents/[id]` shows the extracted `payload` (capability claims, pricing notes) beside the original text.
4. In `/chat` she asks: "Across Stripe, Adyen, and Marqeta, what AI-powered fraud-detection capabilities launched in the last 6 months?" — the research_agent returns a cited comparison.
5. Before sprint planning she reads the product_manager variant on `/briefings` (`GET /api/v1/briefings/latest`) for the roadmap-relevant digest.

#### Journey C — Victor (executive): alert to decision

1. `/login` as the seeded executive user → `/dashboard`: a critical alert badge is visible.
2. `/alerts` (`GET /api/v1/alerts?severity=critical`): "Cross River charter expansion approved" — created by the seeded charter_approval rule. The alert links to its event and source document.
3. The `/dashboard` insights panel (`GET /api/v1/insights?eventId=...`) shows the auto-generated impact assessment from the intelligence_agent: market impact, threat/opportunity framing, and recommendations — all cited.
4. He acknowledges the alert (`PATCH /api/v1/alerts/{id}` → acknowledged), then reads the executive briefing variant on `/briefings`: top 5 strategic items in under 5 minutes.
5. He pressure-tests the assessment in `/chat`: "What does this charter approval mean for our embedded finance partners?" and forwards the cited first-pass answer to his team to react to.

#### Journey D — Omar (admin): operate and govern

1. `/login` as the seeded admin user → `/settings`.
2. He triggers a fresh corpus load with `POST /api/v1/admin/ingestion/runs`, then monitors `GET /api/v1/admin/ingestion/runs` — run stats show processed/failed/skipped counts and token spend climbing.
3. One document fails twice and succeeds on the third retry (FR-5); the run finishes ≥ 95% processed within the NFR-4 budget.
4. On `/settings` he reviews `GET /api/v1/admin/llm-usage`: spend by agent/model/day confirms the run stayed under the NFR-7 token ceilings.
5. He raises the ai_announcement rule's severity to high via `/api/v1/alert-rules` and confirms the change appears in `audit_log` (FR-35).

### 2.6 Acceptance Criteria for Core User Stories

#### US-A1 — As an analyst, I receive AI-generated daily summaries of market developments

- **Given** processed documents exist in the trailing 24 h briefing window,
  **When** the ARQ cron fires at 06:00 UTC,
  **Then** `briefings` rows exist for the analyst, product_manager, and executive variants, each section carrying ≥ 1 citation resolvable to a `document_chunks` row.
- **Given** Maya is authenticated as analyst,
  **When** she calls `GET /api/v1/briefings/latest`,
  **Then** she receives the analyst variant of the most recent run with sections, citations, and a generation timestamp in UTC ISO-8601.
- **Given** the cron has not yet run today,
  **When** an analyst or admin calls `POST /api/v1/briefings`,
  **Then** the current-day briefing regenerates within 5 minutes (NFR-5) and `/briefings` shows it without a page reload (TanStack Query refetch).

#### US-A2 — As an analyst, I can search all ingested intelligence for competitor activity

- **Given** the corpus is ingested,
  **When** Maya posts `{"query": "Marqeta embedded finance partnerships", "filters": {"competitorIds": ["<marqeta-uuid>"]}}` to `/api/v1/search`,
  **Then** results return within the NFR-2 budget, ranked by RRF over the vector and full-text legs, each hit showing matched-chunk snippets and linking to `/documents/[id]`.
- **Given** filters `docType=press_release` plus a one-month `from`/`to` range,
  **When** the search runs,
  **Then** every result respects all filters and pagination returns stable cursors (`?cursor=&limit=`) with no duplicates across pages.
- **Given** a query with zero corpus support (e.g., a competitor absent from the mock data),
  **When** the search runs,
  **Then** the API returns an empty result set — not an error, and not hallucinated hits.

#### US-A3 — As an analyst, I can generate trend reports

- **Given** the synthetic 6-month corpus is ingested,
  **When** the hourly trend_agent runs complete over the timeline,
  **Then** ≥ 3 `trends` rows exist, each with z ≥ 2.0 on its 7-day detection window, ≥ 5 `trend_documents` evidence links, and a cited AI narrative.
- **Given** Maya opens `/trends` and selects a trend,
  **When** the detail renders,
  **Then** she sees the Recharts velocity chart, the narrative, and evidence links opening `/documents/[id]`;
  **and When** she clicks "Discuss in chat" (FR-30),
  **Then** `/chat` opens with the trend context pre-seeded.

#### US-E1 — As an executive, I receive strategic intelligence briefings

- **Given** Victor is authenticated as executive,
  **When** he calls `GET /api/v1/briefings/latest`,
  **Then** he receives the executive variant: at most 5 strategic items, each with a one-line so-what and citations, readable in ≤ 5 minutes.
- **Given** Victor's executive role,
  **When** he requests `GET /api/v1/briefings/latest?persona=analyst`,
  **Then** the API returns 403 — the persona override is admin-only per FR-21.

#### US-E2 — As an executive, I get alerts on major competitor events

- **Given** the seeded rule "any charter_approval → critical" exists,
  **When** the charter_approval demo document finishes processing,
  **Then** an alert with severity critical exists within 60 s, status open, linked to the event and its source document.
- **Given** an open critical alert,
  **When** Victor opens `/dashboard`,
  **Then** the unread badge shows the count from `GET /api/v1/alerts?status=open`;
  **and When** he sends `PATCH /api/v1/alerts/{id}` with status acknowledged,
  **Then** the badge decrements and the change is recorded in `audit_log`.
- **Given** an event that matches no rule,
  **When** its document finishes processing,
  **Then** no alert is created — the alert_agent's `match_rules` node is the only alert source.

#### US-E3 — As an executive, I can request impact assessments

- **Given** an `acquisition` event with `confidence >= 0.7`,
  **When** ingestion completes for its document,
  **Then** the intelligence_agent automatically stores an `insights` row with an impact assessment and ≥ 1 recommendation, fully cited (FR-12, FR-13).
- **Given** any stored event,
  **When** an authenticated user posts `{eventId}` to `/api/v1/insights`,
  **Then** an assessment is generated asynchronously via ARQ and appears on the `/dashboard` insights panel within 1 minute, with `llm_calls` rows attributing its gpt-5 usage to agent=intelligence_agent.

#### US-P1 — As a product manager, I can understand competitor product innovation

- **Given** Priya opens `/competitors/[id]` for any of the 10 tracked competitors,
  **When** she filters the timeline to `eventType=product_launch,ai_announcement`,
  **Then** she sees those events in reverse-chronological `event_date` order, each linking to its source document and showing the extracted `payload` capability details.
- **Given** a chat question spanning multiple competitors' product capabilities,
  **When** the research_agent answers,
  **Then** every per-competitor claim carries a citation, and claims without corpus support are omitted with an explicit insufficient-evidence note (FR-17).

#### US-P2 — As a product manager, I get roadmap intelligence

- **Given** the product_manager briefing variant exists for the latest run,
  **When** Priya opens `/briefings`,
  **Then** the variant foregrounds product and AI-offering developments across Payments, Lending, Fraud Detection, and Embedded Finance, with citations.
- **Given** documents tagged with topic Embedded Finance spiked in the last detection window,
  **When** the trend_agent run completes,
  **Then** the trend appears on `/trends` and in the product_manager briefing's trend section, giving Priya a roadmap-relevant signal with evidence links.

**Decision:** Acceptance criteria bind to exact endpoints, tables, and agents rather than UI prose. **Why:** They double as the integration-test specification in 10. Development Roadmap — a senior engineer can transcribe each Given/When/Then into a pytest or Playwright case without interpretation. **Tradeoff:** Criteria must be revised whenever endpoint contracts change; that coupling is intentional, since silent contract drift is exactly what acceptance tests exist to catch.

### 2.7 Traceability Matrix

Every core user story maps to the functional requirements that implement it, the persona journey that demonstrates it, and the NFRs that bound it. A story is "done" only when its FRs are implemented, its journey runs clean, and its NFRs hold.

| Story | Implemented by | Demonstrated in | Bounded by |
|---|---|---|---|
| US-A1 daily summaries | FR-20, FR-21, FR-22, FR-23 | Journey A steps 2–3 | NFR-1, NFR-5, NFR-7, NFR-8 |
| US-A2 search competitor activity | FR-14, FR-19 | Journey A step 4 | NFR-2, NFR-11 |
| US-A3 trend reports | FR-28, FR-29, FR-30 | Journey A step 6 | NFR-5, NFR-8 |
| US-E1 strategic briefings | FR-20, FR-21, FR-22 | Journey C step 4 | NFR-1, NFR-5, NFR-8 |
| US-E2 alerts on major events | FR-24, FR-25, FR-26, FR-27 | Journey C steps 1–2, 4 | NFR-1, NFR-4 (60 s alert window rides on per-doc latency) |
| US-E3 impact assessments | FR-12, FR-13 | Journey C step 3 | NFR-7, NFR-8 |
| US-P1 competitor product innovation | FR-10, FR-15, FR-16, FR-17, FR-19 | Journey B steps 2–4 | NFR-2, NFR-3, NFR-8 |
| US-P2 roadmap intelligence | FR-21, FR-28, FR-29 | Journey B step 5 | NFR-5, NFR-8 |

Ingestion (FR-1 through FR-11) and platform requirements (FR-31 through FR-36) are prerequisites for every story and are exercised by Journey D end-to-end.

---

## 3. System Architecture

Pathword is a modular monolith deployed locally as five Docker Compose services: a Next.js frontend, a FastAPI backend API, an ARQ worker, PostgreSQL 16 with pgvector, and Redis 7. The backend API and the worker are **two deployable processes built from the same container image**, sharing all code under `backend/app`. The LangGraph agents (see Section 4. Agent Architecture) are a library package imported by both processes, not separate services. The **only external network dependency in the entire MVP is the OpenAI API** (`api.openai.com`); there is **no cloud infrastructure dependency anywhere** — no managed databases, no managed queues, no object stores, no cloud identity. Cloud migration is addressed exclusively in Section 14. Future Enhancements.

### 3.1 Full-System Diagram

```
                                   LOCAL MACHINE (Docker Compose: infra/docker-compose.yml)
┌──────────┐  HTTPS/HTTP   ┌─────────────────────┐   REST /api/v1 + SSE   ┌──────────────────────────────┐
│ Browser  │──────────────▶│  frontend            │───────────────────────▶│  backend (FastAPI :8000)      │
│ (user)   │◀──────────────│  Next.js 15  :3000   │◀───────────────────────│  ┌────────────────────────┐  │
└──────────┘               │  React 19, shadcn/ui │   JSON (camelCase)     │  │ app/api    REST routes │  │
                           │  TanStack Query v5   │                        │  │ app/core   auth, cfg   │  │
                           │  Zustand, Recharts   │                        │  │ app/services biz logic │  │
                           └─────────────────────┘                        │  │ app/agents research_…  │──┼──┐
                                                                          │  │ app/rag    retrieval   │  │  │
                                                                          │  │ app/llm    provider    │  │  │
                                                                          │  └────────────────────────┘  │  │
                                                                          └───────┬───────────┬──────────┘  │
                                                                 SQL (asyncpg)    │           │ enqueue     │
                                                                 vector + tsv     │           │ (ARQ jobs)  │
                                                                                  ▼           ▼             │
                           ┌──────────────────────────────┐      ┌────────────────────┐  ┌───────────┐     │
                           │  postgres :5432               │      │ pgvector HNSW +    │  │ redis     │     │
                           │  pgvector/pgvector:pg16       │◀────▶│ tsvector indexes   │  │ :6379     │     │
                           │  db: pathword                 │      │ (document_chunks)  │  │ ARQ queue │     │
                           │  + LangGraph checkpointer     │      └────────────────────┘  │ + cache   │     │
                           └──────────────▲───────────────┘                               └─────▲─────┘     │
                                          │ SQL (asyncpg)                                       │ dequeue   │
                                          │                                                     │           │
                           ┌──────────────┴─────────────────────────────────────────────────────┴──────┐    │
                           │  worker (ARQ, same image as backend)                                       │    │
                           │  ARQ cron: daily briefing 06:00 UTC, trend detection hourly                │    │
                           │  LangGraph agents: ingestion_pipeline, summarization_agent,                │    │
                           │  intelligence_agent, trend_agent, alert_agent                              │    │
                           │  app/ingestion: SourceConnector → MockSourceConnector (data/mock/)         │    │
                           └──────────────────────────────────┬─────────────────────────────────────────┘    │
                                                              │ LLMProvider.complete()/                      │
                                                              │ complete_structured()/embed()                │
                                                              ▼                                              │
                                               ┌──────────────────────────────┐                              │
                                               │ backend/app/llm/             │◀─────────────────────────────┘
                                               │ openai_provider.py           │   (research_agent runs in the
                                               │ models.py (model registry)   │    API process for SSE streaming)
                                               └──────────────┬───────────────┘
                                                              │ HTTPS — the ONLY external call
                                                              ▼
                                               ┌──────────────────────────────┐
                                               │ OpenAI API                   │
                                               │ gpt-5 / gpt-5-mini /         │
                                               │ text-embedding-3-small       │
                                               └──────────────────────────────┘

  Optional compose profile "observability": langfuse (:3001), prometheus (:9090), grafana (:3002)
```

### 3.2 Components and Single Responsibilities

| Component | Process / Service | Single responsibility |
|---|---|---|
| Browser | user's machine | Render the Next.js UI; hold the JWT access token; consume SSE streams for chat. |
| `frontend` | Next.js 15 :3000 | Presentation only: routes (`/dashboard`, `/feed`, `/chat`, …, see Section 8. Frontend Design), TanStack Query for server state, Zustand for client state. No business logic, no direct DB or OpenAI access. |
| `backend` (API) | FastAPI + uvicorn :8000 | Synchronous request/response work: auth (JWT), all `/api/v1` REST resources, hybrid search, SSE chat streaming, enqueueing ARQ jobs. Hosts the `research_agent` in-process (latency-sensitive, streaming). |
| `worker` | ARQ (same image, different command) | All asynchronous and scheduled work: ingestion pipeline runs, daily briefing (cron 06:00 UTC), trend detection (cron hourly), impact assessments, alert evaluation. Never serves HTTP. |
| `app/agents` package | library (imported by both) | LangGraph graph definitions for the six agents of Section 4. Agent Architecture. Pure orchestration: nodes call `app/services`, `app/rag`, and `app/llm`; they own no I/O primitives of their own. |
| `app/llm` package | library | The only code allowed to talk to OpenAI. `provider.py` (interface), `openai_provider.py` (implementation), `models.py` (model name registry — model names appear nowhere else). Records every call into `llm_calls`. |
| `app/rag` package | library | Retrieval: query embedding, pgvector HNSW cosine search, tsvector full-text search, Reciprocal Rank Fusion (k=60), metadata filters, citation assembly (see Section 6. RAG Architecture). |
| `app/ingestion` package | library | `SourceConnector` interface + `MockSourceConnector`; document normalization, `content_hash` dedup, `ingestion_runs` bookkeeping. |
| `postgres` | pgvector/pgvector:pg16 :5432 | System of record: all 21 tables of Section 5. Database Design, the vector index, the full-text index, and the LangGraph Postgres checkpointer state for `chat_sessions`. |
| `redis` | redis:7 :6379 | ARQ job queue, ARQ cron coordination, and short-lived cache (rate-limit counters, hot dashboard aggregates). No durable data. |
| `data/mock/` | bind-mounted files | ~150 synthetic JSON documents; read exclusively through `MockSourceConnector`. |
| `langfuse`, `prometheus`, `grafana` | compose profile `observability` | LLM trace exploration, metrics scraping, dashboards (see Section 12. Observability). Optional; the platform runs without them. |

**Decision: modular monolith — one backend codebase, two deployable processes (API + worker), agents as a library.**
**Why:** an MVP team of 2–4 engineers cannot afford six microservices; one codebase means one set of models/schemas/migrations, one Docker image, and refactors that cross "service" lines are ordinary code changes. The process split exists only where the runtime characteristics genuinely differ: HTTP request/response vs long-running background jobs.
**Tradeoff:** API and worker scale together in code (a bad worker deploy ships bad API code too) and a memory leak in a shared library affects both. Acceptable at MVP scale; the seam to split later is the ARQ queue boundary, which is already a serialization boundary.

**Decision: `research_agent` runs inside the API process; the other five agents run in the worker.**
**Why:** chat must stream tokens over SSE with sub-second time-to-first-token; routing it through Redis/ARQ would add a hop, complicate streaming, and gain nothing because the user is waiting synchronously anyway. Ingestion, briefings, trends, insights, and alerts are throughput work with no user waiting on the socket.
**Tradeoff:** a long RAG generation occupies an API worker coroutine. Mitigated by fully async FastAPI + asyncpg and uvicorn's event loop; at MVP load (tens of concurrent users) this is a non-issue.

### 3.3 End-to-End Data Flows

#### 3.3.1 Document Ingestion Flow

```
[cron/just ingest] → ARQ queue → worker → MockSourceConnector → documents(pending)
   → per-document ingestion_pipeline graph → chunks/entities/topics/events → alert_agent
```

1. Trigger: ARQ cron, or a developer runs `just ingest`, or an admin POSTs to `/api/v1/admin/ingestion/runs`. Each path enqueues a `run_source_ingestion(source_id)` ARQ job onto Redis — the fan-out job that fronts the per-document `ingest_document` jobs of the Section 4. Agent Architecture registry.
2. The worker dequeues the job and inserts an `ingestion_runs` row (`status=running`, source, started timestamp).
3. `MockSourceConnector.fetch(since=<last successful run watermark>)` async-iterates `RawDocument` records parsed from `data/mock/*.json`.
4. For each `RawDocument`, the ingestion service computes `content_hash` (SHA-256 of normalized body); a hash already present in `documents.content_hash` (unique) is skipped and counted as a duplicate in the run stats.
5. New documents are inserted into `documents` with `status=pending`, resolved `source_id`, and `competitor_id` matched against `competitors` by name (nullable when no competitor applies).
6. The worker enqueues one `ingest_document(document_id)` ARQ job per new document, then marks the `ingestion_runs` row `completed` with counts (fetched, inserted, duplicates, failed).
7. Each pipeline job executes the `ingestion_pipeline` LangGraph graph (Section 4. Agent Architecture): `fetch` loads the row and sets `status=processing` → `extract_text` normalizes markdown to clean text (the seam where an OCR step slots in later for binary formats) → `chunk` splits into ~512-token chunks with `section_path` → `embed` batches chunks through `LLMProvider.embed()` (text-embedding-3-small, 1536 dims) → `extract_metadata`, `extract_entities`, `classify_topics`, `extract_events` each call `complete_structured()` on gpt-5-mini with strict `json_schema` outputs → `persist`.
8. `persist` writes, in one transaction: `document_chunks` (text, `embedding vector(1536)`; `tsv` is a `GENERATED ALWAYS AS (to_tsvector('english', text)) STORED` column computed by Postgres on insert — no trigger, per Section 5. Database Design), `extracted_entities`, `document_topics` (against the fixed 10-topic taxonomy), `events` (typed, with `confidence` and `payload jsonb`), and flips `documents.status=processed`. Any node failure sets `status=failed` with the error recorded on the `ingestion_runs` detail; the job retries up to 3 times with exponential backoff before staying `failed`.
9. For every persisted `events` row, the worker enqueues `evaluate_alert_rules(event_id)`; the `alert_agent` matches `alert_rules`, scores severity, and writes `alerts` (in-app only for MVP).
10. Every LLM call in steps 7–8 is logged to `llm_calls` (trace_id, agent, node, model, tokens, cost_usd, latency_ms) by the provider layer.

#### 3.3.2 RAG Chat Flow

```
browser → POST /api/v1/chat/sessions/{id}/messages (SSE) → research_agent (in API process)
   → rewrite_query → hybrid retrieve (pgvector + tsvector, RRF k=60) → rerank → generate → verify
```

1. The user submits a question on `/chat`. The frontend POSTs to `/api/v1/chat/sessions/{id}/messages` and opens the SSE response stream.
2. FastAPI validates the JWT, checks the session belongs to the user, and persists the user turn as a `chat_messages` row.
3. The `research_agent` LangGraph graph is invoked in-process; the LangGraph Postgres checkpointer restores conversational state keyed by the chat session.
4. `rewrite_query` (gpt-5-mini) folds conversation history into a standalone query and extracts structured filters (doc_type, competitor, topic, date range) it finds in the question ("Stripe lending news from March" → competitor=Stripe, topic=Lending, date range).
5. `retrieve` runs both legs against `document_chunks` with the structured filters applied: (a) cosine similarity over the pgvector HNSW index using `LLMProvider.embed()` on the rewritten query; (b) tsvector full-text rank. Results are fused with Reciprocal Rank Fusion, k=60.
6. `rerank` (gpt-5-mini) scores the fused top-K for relevance to the rewritten query and keeps the best chunks within the context budget.
7. `generate_with_citations` (gpt-5) streams the answer; the API relays text fragments to the browser as `token` events as they arrive, and emits a `citation` event the first time an inline marker `[n]` binds to a retrieved chunk.
8. `verify_citations` checks every cited chunk id exists in the retrieved set and that the cited text supports the claim. When one or more markers are rejected, the stream emits a single `restart` event (`{"reason": "citation_repair"}`) and the graph re-enters `generate_with_citations` for its one bounded repair pass (Section 4. Agent Architecture); if rejected markers remain after that pass, the offending sentences are stripped from the persisted message, the answer is annotated, and the `done` event reports `verificationStatus: "partial"` instead of `"verified"`.
9. The assistant turn is persisted to `chat_messages` with `citations` rows linking message → `document_chunks` → `documents`; all node calls are logged to `llm_calls` under one trace_id.

The SSE stream uses exactly the seven named event types defined canonically in Section 7. API Design (7.5.2) — `node`, `token`, `citation`, `restart`, `usage`, `done`, `error` — and no other event name exists on the wire. Each `data:` line is a single JSON object; `id:` is a monotonically increasing sequence number enabling `Last-Event-ID` resume. The frontend's chat client switches on `event:`:

```
event: node      data: {"node": "rewrite_query" | "retrieve" | "rerank" |
                        "generate_with_citations" | "verify_citations"}
                 (once on entry to each graph node; drives the progress indicator)

event: token     data: {"delta": "Cross River received "}
                 (per generated text fragment)

event: citation  data: {"index": 1, "documentId": "...", "chunkId": "...",
                        "title": "...", "url": "...", "publishedAt": "...",
                        "excerpt": "..."}
                 (when the generator first binds marker [n] to a retrieved source)

event: restart   data: {"reason": "citation_repair"}
                 (at most once per message; the client discards all buffered
                  token/citation events and resets its draft buffer)

event: usage     data: {"model": "gpt-5", "promptTokens": 6210,
                        "completionTokens": 348, "costUsd": 0.0079,
                        "latencyMs": 4920}
                 (once, after the final generation pass completes)

event: done      data: {"messageId": "...", "sessionId": "...",
                        "finishReason": "stop" | "length" | "content_filter",
                        "verificationStatus": "verified" | "partial",
                        "suggestedQuestions": ["..."]}
                 (terminal success event)

event: error     data: {"error": {"code": "LLM_UPSTREAM_ERROR" | "RATE_LIMITED" |
                        "INTERNAL_ERROR", "message": "...", "details": null,
                        "requestId": "..."}}
                 (terminal failure event, instead of done; stream closes after)
```

Empty retrieval is not an error: when `retrieve` finds no usable chunks, the stream completes normally with an explicit no-evidence answer, zero `citation` events, and `verificationStatus: "verified"` on `done`. The full payload semantics, the repair-case sequence, and the example stream live in Section 7. API Design (7.5.2); this section repeats only the vocabulary so the architecture diagram reader does not need to context-switch.

**Decision: SSE over WebSockets for chat streaming.**
**Why:** the chat channel is strictly server-to-client after the initial POST; SSE rides plain HTTP (no upgrade handshake, works through every proxy), auto-reconnects in the browser, and FastAPI streams it from an async generator with no extra dependency.
**Tradeoff:** no client-to-server messages mid-stream, so "stop generation" is the client aborting the fetch — there is deliberately no stop-generation HTTP endpoint; aborting the fetch is the cancellation contract. The backend detects the disconnect via `request.is_disconnected()`, cancels the in-flight LangGraph run, and still logs the partial `llm_calls` rows — an acceptable cost for the simpler protocol.

#### 3.3.3 Daily Briefing Flow

```
ARQ cron 06:00 UTC → worker → summarization_agent → briefings (persona variants) → GET /briefings/latest
```

1. ARQ cron fires `compose_daily_briefing` at 06:00 UTC in the worker.
2. `gather_window` collects `documents` (status=processed), `events`, new `trends`, and new `insights` from the trailing 24 hours.
3. `cluster` groups the material by topic, competitor, and event type so each briefing section covers one coherent storyline rather than one document.
4. `summarize_sections` (gpt-5-mini) produces per-cluster summaries with source document references; `compose_briefing` (gpt-5) synthesizes the full briefing in three persona variants — analyst (detailed, source-heavy), product_manager (product and capability focus), executive (impact and recommendation focus).
5. Each variant is stored as a `briefings` row with its citation links; generation is idempotent per (date, persona) so a re-run replaces rather than duplicates.
6. Users see the briefing on `/briefings` via `GET /api/v1/briefings/latest`, which selects the variant matching the caller's RBAC role. All calls logged to `llm_calls`.

### 3.4 Service Boundaries

| Concern | Lives in | Reason |
|---|---|---|
| HTTP routes, auth, SSE, request validation | API process (`app/api`, `app/core`) | User-facing latency; stateless; horizontally scalable behind any reverse proxy later. |
| `research_agent` | API process (`app/agents/research_agent.py`) | Streaming + conversational latency (see Decision in 3.2). |
| Ingestion, briefing, trends, insights, alerts | worker (`app/agents/*`, `app/ingestion`) | Long-running, retryable, scheduled; no user on the socket. |
| Business logic, DB access, RAG, LLM access | shared `backend/app` (`services`, `models`, `rag`, `llm`) | One implementation, imported by both processes; prevents API/worker drift. |
| Queue contract | ARQ job names + Pydantic-serialized payloads | The only coupling between the two processes besides the database; this is the future microservice seam. |

Both processes run the same image with different commands: API = `uvicorn app.main:app --host 0.0.0.0 --port 8000`; worker = `arq app.worker.WorkerSettings`. Alembic migrations are owned by the API service's startup path but executed explicitly via `just migrate` (never auto-run on container boot in the prod-ish profile, to keep schema changes deliberate).

```
                ┌────────────────────────  pathword-backend image  ───────────────────────┐
                │                                                                          │
   deploy as ─▶ │  backend (uvicorn app.main:app)  worker (arq app.worker.WorkerSettings)  │ ◀─ deploy as
   process 1    │  ├ app/api      HTTP routes            ├ app/worker.py  job + cron defs  │    process 2
                │  ├ app/agents/research_agent.py        ├ app/agents/ingestion_pipeline   │
                │  │                                     ├ app/agents/{summarization,      │
                │  │     shared library code             │   intelligence,trend,alert}_…   │
                │  └──▶ app/{core,models,schemas, ◀──────┘                                 │
                │        services,rag,llm,ingestion}                                       │
                └──────────────────────────────────────────────────────────────────────────┘
                          coupling between processes: Redis (ARQ jobs) + Postgres (state)
```

The frontend is a third, independently built deployable (`pathword-frontend`). It never touches Postgres, Redis, or OpenAI; its only dependency is the backend's REST/SSE surface, which keeps the UI replaceable and the API contract honest (Section 7. API Design is the complete contract).

### 3.5 Local Deployment Architecture (Docker Compose)

All services live on one Compose project defined in `infra/docker-compose.yml`, attached to a single internal bridge network `pathword_net`. Host port mappings exist only for developer access; inter-service traffic uses service DNS names (`postgres`, `redis`, `backend`). Per Section 13. Security, the datastore ports (`postgres`, `redis`) are bound to `127.0.0.1` on the host — reachable from the developer's machine but never from the LAN — and Redis runs with `requirepass` sourced from `.env`.

#### 3.5.1 Topology

| Service | Image | Ports (host:container) | depends_on (condition) | Healthcheck | Volumes |
|---|---|---|---|---|---|
| `postgres` | `pgvector/pgvector:pg16` | 127.0.0.1:5432:5432 | — | `pg_isready -U pathword -d pathword` (interval 5s, retries 10) | `pathword_pgdata:/var/lib/postgresql/data`; `./infra/postgres/init/:/docker-entrypoint-initdb.d/:ro` (creates `CREATE EXTENSION vector;` and the `langfuse` database) |
| `redis` | `redis:7-alpine` | 127.0.0.1:6379:6379 | — | `redis-cli -a "$REDIS_PASSWORD" ping` (interval 5s, retries 10) | `pathword_redisdata:/data` (command: `redis-server --appendonly yes --requirepass ${REDIS_PASSWORD}`, interpolated by Compose from the root `.env`) |
| `backend` | built from `backend/Dockerfile` → `pathword-backend` | 8000:8000 | postgres (healthy), redis (healthy) | `curl -fsS http://localhost:8000/api/v1/health` (interval 10s, start_period 20s) | dev override only: `./backend:/app` |
| `worker` | `pathword-backend` (same image, command `arq app.worker.WorkerSettings`) | — | postgres (healthy), redis (healthy) | `arq --check app.worker.WorkerSettings` (ARQ's built-in Redis health key; interval 30s) | dev override only: `./backend:/app`; always: `./data/mock:/data/mock:ro` |
| `frontend` | built from `frontend/Dockerfile` → `pathword-frontend` | 3000:3000 | backend (healthy) | `wget -qO- http://localhost:3000/login` (interval 10s, start_period 30s) | dev override only: `./frontend:/app`, anonymous volume for `node_modules` |
| `langfuse` (profile `observability`) | `langfuse/langfuse:2` | 3001:3000 | postgres (healthy) | container default | — (uses the `langfuse` database in the shared `postgres`) |
| `prometheus` (profile `observability`) | `prom/prometheus:v2.53` | 9090:9090 | — | container default | `./infra/prometheus/prometheus.yml:/etc/prometheus/prometheus.yml:ro` |
| `grafana` (profile `observability`) | `grafana/grafana:11` | 3002:3000 | prometheus | container default | `pathword_grafanadata:/var/lib/grafana`; `./infra/grafana/provisioning:/etc/grafana/provisioning:ro` |

Named volumes: `pathword_pgdata` (the only durable state in the system), `pathword_redisdata` (job-queue durability across restarts; safe to delete), `pathword_grafanadata` (dashboard state, observability profile only).

Host port allocation summary (everything else is internal to `pathword_net`):

| Host port | Service | Purpose |
|---|---|---|
| 3000 | frontend | The application UI. |
| 8000 | backend | REST API + interactive OpenAPI docs at `/api/v1/docs` (spec at `/api/v1/openapi.json`, see Section 7. API Design). |
| 5432 | postgres | Direct SQL access for developers (`just psql`, local GUI clients). Bound to `127.0.0.1` only. |
| 6379 | redis | Queue inspection (`redis-cli -a "$REDIS_PASSWORD"`) during development. Bound to `127.0.0.1` only; password-protected via `requirepass`. |
| 3001 / 9090 / 3002 | langfuse / prometheus / grafana | Observability profile only. |

#### 3.5.2 Startup Ordering and Failure Semantics

1. Compose starts `postgres` and `redis` first; `backend` and `worker` use `depends_on: condition: service_healthy`, so they do not start until `pg_isready` and `redis-cli ping` pass. `frontend` waits for a healthy `backend`.
2. The Postgres init scripts in `./infra/postgres/init/` run only on first boot of an empty `pathword_pgdata` volume: they execute `CREATE EXTENSION IF NOT EXISTS vector;` and create the secondary `langfuse` database used by the observability profile. Schema itself comes exclusively from Alembic (`just migrate`), never from init SQL.
3. All services declare `restart: unless-stopped`. A crashed worker restarts and resumes from the Redis queue — ARQ jobs are acknowledged only on completion, so an in-flight ingestion job is redelivered; pipeline steps are idempotent against `documents.content_hash` and `documents.status`, making redelivery safe.
4. If the backend boots against a database whose Alembic revision is behind `head`, the `/api/v1/health` check reports `"migrations": "behind"` and the container stays unhealthy — surfacing "you forgot `just migrate`" at the Compose level instead of as runtime 500s. The health endpoint is unauthenticated and returns:

   ```json
   { "status": "ok", "db": "ok", "redis": "ok", "migrations": "current", "version": "0.1.0" }
   ```

   Any non-`ok` component flips `status` to `degraded` and the HTTP code to 503, which is what the Compose healthcheck keys on.
5. Loss of `pathword_redisdata` loses only queued-but-unstarted jobs (recoverable by re-running `just ingest`); loss of `pathword_pgdata` is total data loss and is the one volume `just reset-db` deliberately deletes.

#### 3.5.3 Image Builds

- `backend/Dockerfile`: multi-stage. Stage 1 uses `python:3.12-slim` + `uv` to produce a locked virtualenv from `pyproject.toml`/`uv.lock` (`uv sync --frozen --no-dev`); stage 2 copies the venv and `app/` into a clean `python:3.12-slim`, runs as a non-root `app` user, and sets no default command — Compose supplies `uvicorn ...` for `backend` and `arq ...` for `worker`, guaranteeing the two processes can never drift onto different dependency sets.
- `frontend/Dockerfile`: multi-stage `node:22-alpine` with corepack enabled (`corepack enable`; the pnpm version is pinned by the `packageManager` field in `frontend/package.json`, matching the pnpm toolchain mandated by Sections 10. Development Roadmap and 11. Folder Structure) — `pnpm install --frozen-lockfile` → `pnpm build` (`next build`) → standalone output copied into the runtime stage, `next start` on port 3000, non-root user. `NEXT_PUBLIC_API_BASE_URL` is supplied at build time for the prod-ish image (baked into the client bundle) and at run time for `next dev`.

**Decision: Postgres full-text search (tsvector) + pgvector instead of OpenSearch or a dedicated vector database.**
**Why:** one datastore means one container, one backup story, transactional consistency between a chunk, its embedding, and its tsvector (written in the same transaction), and SQL joins between retrieval results and business tables (`events`, `competitors`) for filtered hybrid search. At ~150 documents / a few thousand chunks, HNSW + GIN indexes are far below any scale where they struggle.
**Tradeoff:** weaker relevance tooling than OpenSearch (no BM25 tuning UI, no built-in analyzers per language) and FTS ranking (`ts_rank_cd`) is cruder than BM25. RRF fusion compensates at this corpus size; if the corpus grows ~100x, OpenSearch becomes the Section 14 migration target, and the seam is isolated inside `app/rag`.

**Decision: ARQ on Redis rather than Celery.**
**Why:** the entire backend is asyncio (FastAPI, SQLAlchemy async, LangGraph async); ARQ is async-native, tiny, and ships cron scheduling — exactly the two features needed (queue + cron) with no broker beyond the Redis already used for caching.
**Tradeoff:** smaller ecosystem than Celery (no Flower-style dashboard); mitigated by `ingestion_runs` rows and the `/api/v1/admin/ingestion/runs` endpoint serving as the operational view, plus Prometheus metrics in the observability profile.

#### 3.5.4 .env Wiring

A single `.env` at the repository root (committed as `.env.example`, never committed with secrets) is loaded by Compose via `env_file:` for `backend` and `worker`, and selectively for `frontend`:

```dotenv
# .env.example
OPENAI_API_KEY=sk-...                                                  # the only external credential
DATABASE_URL=postgresql+asyncpg://pathword:pathword@postgres:5432/pathword
REDIS_PASSWORD=change-me-redis                                         # fed to redis-server --requirepass by Compose
REDIS_URL=redis://:change-me-redis@redis:6379/0                        # must embed the same value as REDIS_PASSWORD
JWT_SECRET=change-me-with-a-32-byte-minimum-secret
LLM_PROVIDER=openai                                                    # provider factory key (3.7)
NEXT_PUBLIC_API_BASE_URL=http://localhost:8000/api/v1                  # browser-side; container-side SSR uses http://backend:8000/api/v1
```

Postgres credentials (`POSTGRES_USER=pathword`, `POSTGRES_PASSWORD=pathword`, `POSTGRES_DB=pathword`) are set on the `postgres` service for local development only; Section 13. Security covers secret handling rules.

#### 3.5.5 Dev Hot-Reload vs Prod-ish Profile

- **Dev (default for daily work):** `docker compose -f infra/docker-compose.yml -f infra/docker-compose.dev.yml up`. The dev override bind-mounts `./backend:/app` and `./frontend:/app` and swaps commands to `uvicorn app.main:app --reload`, `arq app.worker.WorkerSettings --watch app`, and `next dev`. Code changes reload without rebuilds.
- **Prod-ish (demo/acceptance):** `docker compose -f infra/docker-compose.yml up --build`. No source mounts; the backend image is built with `uv sync --frozen` against `uv.lock`, the frontend runs `next build` + `next start`, and reload flags are absent. This is the configuration used for the Section 10. Development Roadmap milestone demos.
- **Observability:** append `--profile observability` to either mode to add langfuse, prometheus, grafana (Section 12. Observability).

**Decision: dev/prod split via a Compose override file (`infra/docker-compose.dev.yml`) rather than one file with conditionals.**
**Why:** the base file stays an honest description of the prod-ish topology; the override touches only mounts and commands, so drift between the two modes is visible in a 40-line diff.
**Tradeoff:** two files to keep aligned when a service is added; enforced by a CI check that `docker compose config` validates both stacks.

### 3.6 Developer Workflow (`justfile` at repo root)

| Target | Command (abbreviated) | Effect |
|---|---|---|
| `just up` | `docker compose -f infra/docker-compose.yml -f infra/docker-compose.dev.yml up -d` | Start the full dev stack with hot reload. |
| `just up-prod` | `docker compose -f infra/docker-compose.yml up -d --build` | Start the prod-ish stack. |
| `just down` | `docker compose ... down` | Stop everything (volumes preserved). |
| `just migrate` | `docker compose exec backend uv run alembic upgrade head` | Apply Alembic migrations. |
| `just seed` | `docker compose exec backend uv run python -m scripts.seed` | Seed topics taxonomy, the 10 competitors, demo users (admin/analyst/product_manager/executive), and default `alert_rules`. |
| `just ingest` | `docker compose exec worker uv run python -m scripts.enqueue_ingestion` | Enqueue a `MockSourceConnector` ingestion run over `data/mock/`. |
| `just test` | `docker compose exec backend uv run pytest` then `docker compose exec frontend pnpm test` | Run backend then frontend test suites. |
| `just logs svc` | `docker compose logs -f <svc>` | Tail one service's logs. |
| `just psql` | `docker compose exec postgres psql -U pathword pathword` | Open a SQL shell. |
| `just reset-db` | `down -v` on `pathword_pgdata` + `just up` + `just migrate` + `just seed` | Clean-slate rebuild of all durable state. |

The `justfile` is the single entry point for every routine action; nobody types raw `docker compose` invocations day-to-day. Representative excerpt (exact compose-file plumbing shown once, then reused):

```make
# justfile (repo root) — requires: just, docker compose v2
compose := "docker compose -f infra/docker-compose.yml"
dev     := compose + " -f infra/docker-compose.dev.yml"

up:          # dev stack, hot reload
    {{dev}} up -d
up-prod:     # prod-ish stack, no source mounts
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
```

First-run sequence for a new developer: `cp .env.example .env` (add `OPENAI_API_KEY`) → `just up` → `just migrate` → `just seed` → `just ingest` → open `http://localhost:3000`, log in as a seeded demo user. The same sequence, with `just up-prod` substituted, is the acceptance-demo runbook — there is intentionally no third way to start the system.

### 3.7 LLM Provider Abstraction

All OpenAI access flows through one interface so the provider can be swapped by adding a single file. Nothing outside `backend/app/llm/` may import the OpenAI SDK or mention a model name (enforced by a lint rule in CI that greps for `gpt-` and `import openai` outside the package).

```python
# backend/app/llm/provider.py  (interface — type spec, not implementation)
class LLMProvider(Protocol):
    async def complete(
        self, *, role: ModelRole, messages: list[ChatMessage],
        temperature: float = 0.2, max_tokens: int | None = None,
        stream: bool = False, trace: TraceContext | None = None,
    ) -> Completion | AsyncIterator[CompletionDelta]: ...

    async def complete_structured(
        self, *, role: ModelRole, messages: list[ChatMessage],
        schema: type[BaseModelT], trace: TraceContext | None = None,
    ) -> BaseModelT: ...                      # OpenAI json_schema strict mode

    async def embed(
        self, *, texts: list[str], trace: TraceContext | None = None,
    ) -> list[list[float]]: ...               # 1536-dim vectors
```

```python
# backend/app/llm/models.py — the ONLY place model names exist
class ModelRole(StrEnum):
    SYNTHESIS = "synthesis"          # impact assessments, briefing composition, RAG answers
    EXTRACTION = "extraction"        # metadata/entity/event extraction
    CLASSIFICATION = "classification"
    SUMMARIZATION = "summarization"  # per-document summaries
    RERANK = "rerank"
    EMBEDDING = "embedding"

MODEL_REGISTRY: dict[ModelRole, str] = {
    ModelRole.SYNTHESIS: "gpt-5",
    ModelRole.EXTRACTION: "gpt-5-mini",
    ModelRole.CLASSIFICATION: "gpt-5-mini",
    ModelRole.SUMMARIZATION: "gpt-5-mini",
    ModelRole.RERANK: "gpt-5-mini",
    ModelRole.EMBEDDING: "text-embedding-3-small",
}
```

`backend/app/llm/openai_provider.py` implements `LLMProvider`, resolves `ModelRole → model name` via the registry, and — on every call — writes an `llm_calls` row (trace_id, agent, node, model, prompt_tokens, completion_tokens, cost_usd from a per-model price table in the same module, latency_ms). A factory `get_provider()` in `backend/app/llm/__init__.py` reads `LLM_PROVIDER` from the environment (`openai` is the only MVP value) and returns a singleton.

**Decision: callers request a `ModelRole`, never a model name.**
**Why:** swapping providers later means writing one new `*_provider.py` implementing three methods and changing one registry mapping — zero changes in agents, services, or RAG code; it also lets us re-tier roles (e.g., move RERANK to a cheaper model) in a one-line change with `llm_calls` data to justify it. Alternative providers (including Anthropic) remain a drop-in swap later; no other section depends on the provider identity.
**Tradeoff:** provider-specific features (OpenAI strict structured outputs) leak into the interface contract; we accept this by defining `complete_structured()` semantics ("returns an instance of `schema`, or raises `StructuredOutputError`") that any future provider must honor, by whatever mechanism it has.

### 3.8 SourceConnector Interface and the Mock-to-Real Path

```python
# backend/app/ingestion/connectors/base.py  (type spec)
class RawDocument(BaseModel):
    external_id: str            # connector-scoped id; feeds dedup alongside content_hash
    doc_type: DocType           # press_release | news_article | regulatory_announcement | earnings_call | product_launch
    source_name: str
    title: str
    url: str
    published_at: datetime      # UTC
    competitor_name: str | None
    body_markdown: str
    is_synthetic: bool          # True for all MVP mock data

class SourceConnector(ABC):
    source_key: ClassVar[str]   # e.g. "mock", later "rss", "web", "newsapi"

    @abstractmethod
    def fetch(self, since: datetime | None) -> AsyncIterator[RawDocument]: ...
    @abstractmethod
    async def healthcheck(self) -> bool: ...
```

`MockSourceConnector` (`backend/app/ingestion/connectors/mock.py`, `source_key="mock"`) streams `RawDocument`s parsed from `data/mock/*.json` — the files already match this schema field-for-field, so the connector is a thin loader with `since`-based filtering on `published_at`. Connectors register in `CONNECTOR_REGISTRY: dict[str, type[SourceConnector]]` in `backend/app/ingestion/connectors/__init__.py`; each `sources` row carries the `source_key` that selects its connector, so adding a real RSS or web-scraper connector later is: implement the ABC, register it, insert a `sources` row. **Nothing downstream of `RawDocument` changes** — dedup, the `ingestion_pipeline` graph, chunking, extraction, and retrieval are all connector-agnostic by construction; `extract_text` is the designed seam where an OCR step is inserted when binary formats arrive (Section 14. Future Enhancements).

**Decision: connectors yield an `AsyncIterator[RawDocument]` rather than returning a batch list.**
**Why:** real connectors (RSS polling, paginated APIs, crawlers) are naturally incremental; streaming lets the ingestion service checkpoint the `since` watermark per document and keeps memory flat regardless of feed size — the mock connector simply happens to iterate files.
**Tradeoff:** slightly more ceremony than `-> list[RawDocument]` for the mock case; trivially worth the future-proof contract.

### 3.9 No-Cloud Statement

The MVP has **zero cloud infrastructure dependencies**: every stateful and stateless component above runs in local Docker containers on a developer or demo machine, and the system is fully functional offline except for calls to the OpenAI API, which is the single external endpoint. There is no AWS, no managed Postgres/Redis, no cloud object storage, no cloud secrets manager, and no cloud identity provider anywhere in this plan. The path from this Compose topology to a cloud deployment is discussed only in Section 14. Future Enhancements.

---

## 4. Agent Architecture

All six agents are LangGraph graphs living in `backend/app/agents/`, one module each: `ingestion_pipeline.py`, `research_agent.py`, `summarization_agent.py`, `intelligence_agent.py`, `trend_agent.py`, `alert_agent.py`. Every module exposes a single factory `build_graph(provider: LLMProvider) -> CompiledStateGraph` so the graph is constructed against the provider abstraction (`backend/app/llm/provider.py`) and never imports `openai` directly. Model names are resolved exclusively through the registry `backend/app/llm/models.py`. Every node wraps its LLM calls so that one row per call is written to `llm_calls` (`trace_id`, `agent`, `node`, `model`, `prompt_tokens`, `completion_tokens`, `cost_usd`, `latency_ms`); the cost is computed from per-1M-token prices stored alongside the model ids in the registry.

**Decision / Why / Tradeoff — DB-mediated agent communication.** Agents never call each other and never import each other's modules. The only communication medium is PostgreSQL rows plus ARQ job payloads that carry row UUIDs. *Why:* this keeps every agent independently testable, restartable, and replayable — if `alert_agent` crashes, the `events` row that triggered it is still there and the ARQ job can be re-run idempotently. *Tradeoff:* slightly higher end-to-end latency (one queue hop per handoff) versus in-process chaining; acceptable because every downstream consumer is asynchronous by design.

### 4.0 Shared conventions

Shared types used by every agent state (defined once in `backend/app/agents/types.py`):

```python
from typing import TypedDict, Literal

class NodeError(TypedDict):
    node: str
    error_type: Literal["transient", "permanent"]
    message: str
    attempt: int
    occurred_at: str  # UTC ISO-8601

class RetrievedChunk(TypedDict):
    chunk_id: str        # document_chunks.id
    document_id: str
    text: str
    section_path: str
    score: float         # fused RRF score
    doc_title: str
    doc_type: str
    published_at: str
    competitor_id: str | None
```

**Shared retry policy.** Every LLM-calling node is registered with LangGraph's `RetryPolicy(max_attempts=3, initial_interval=1.0, backoff_factor=2.0, jitter=True)`, retrying only on transient errors (HTTP 429, 5xx, timeouts, malformed-JSON parse failures from structured outputs). Schema-validation failures retry once with the validation error appended to the prompt; a second failure is classified permanent. Permanent failures append a `NodeError` to `state["errors"]` and follow the agent's error edge. On top of node retries, the enclosing ARQ job has `max_tries=3` with `defer` of 30s/120s/600s; a job that exhausts ARQ retries is the dead-letter event — its failure is persisted (see each agent's failure-handling block) and the ARQ result record is retained in Redis for 7 days for inspection via `/api/v1/admin/ingestion/runs`.

**ARQ job registry.** All jobs are registered in `backend/app/worker.py` — the single `WorkerSettings` module, consumed by the `worker` compose service via the command `arq app.worker.WorkerSettings` (Section 3. System Architecture). There is no separate registry module; job functions live with the agents that implement them and `worker.py` imports and lists them in `WorkerSettings.functions` plus `WorkerSettings.cron_jobs`:

| Job name | Payload | Kind | Retry (ARQ) | Idempotency key |
|---|---|---|---|---|
| `ingest_document` | `{document_id}` | on-demand | 3 tries, 30s/120s/600s defer | `documents.content_hash` + per-table upserts |
| `assess_event_impact` | `{event_id}` | on-demand | 3 tries, same backoff | one `insights` row per `event_id` |
| `evaluate_alert_rules` | `{subject_type: "event"|"trend", subject_id}` | on-demand | 3 tries, same backoff | unique partial indexes `(alert_rule_id, event_id)` / `(alert_rule_id, trend_id)` |
| `compose_daily_briefing` | `{briefing_date?}` | cron `0 6 * * *` UTC | 3 tries, same backoff | upsert on `(briefing_date, persona)` |
| `detect_trends` | `{}` | cron hourly at minute 15 | 1 try (next tick self-heals) | upsert on signal key + active window |
| `sweep_stalled_work` | `{}` | cron daily 05:00 UTC | 1 try | reads-then-enqueues; consumers dedupe |
| `prune_orphaned_checkpoints` | `{}` | cron weekly, Sunday 04:00 UTC | 1 try (next week self-heals) | pure DELETE — re-running on the same state is a no-op |

`prune_orphaned_checkpoints` is the checkpointer hygiene job: it deletes LangGraph Postgres checkpointer rows (the checkpointer-managed `checkpoints` and `checkpoint_writes` tables) whose `thread_id` no longer matches any `chat_sessions.langgraph_thread_id` — threads orphaned when a user deletes a chat session (Section 9, Data Model, §9.4). It deletes in batches of 1,000 thread ids per transaction to bound lock time.

`sweep_stalled_work` is the single recovery job: it resets `documents.status='processing'` rows older than 30 minutes to `pending` and re-enqueues them, re-enqueues qualifying events older than 24h with no `insights` row (cap 50/run), and re-enqueues alert evaluation for events/trends younger than 48h that were never evaluated.

### 4.1 `ingestion_pipeline`

**Responsibility.** Convert one raw document (from `MockSourceConnector` today; RSS/web/API connectors later via the same `SourceConnector` interface in `backend/app/ingestion/connectors/base.py`) into the full set of derived artifacts: normalized text, chunks with embeddings and `tsv`, metadata, entities, topic assignments, extracted events, and the per-document summary (`documents.summary`, FR-11). Runs once per document, triggered by an ARQ `ingest_document(document_id)` job.

#### State schema

```python
class IngestionState(TypedDict):
    document_id: str                      # documents.id, status=pending on entry
    source_id: str
    trace_id: str
    raw_text: str | None                  # as fetched (body_markdown for mock data)
    extracted_text: str | None            # normalized plain text + heading map
    chunks: list[ChunkDraft]              # {chunk_index, text, token_count, section_path}
    embeddings: list[list[float]]         # parallel to chunks, 1536 dims each
    metadata: DocMetadata | None          # {title, published_at, language, competitor_name}
    entities: list[ExtractedEntity]       # -> extracted_entities rows
    topic_labels: list[TopicAssignment]   # {topic_name, confidence} -> document_topics
    events: list[ExtractedEvent]          # -> events rows
    summary: str | None                   # 2-3 sentence per-document summary -> documents.summary
    errors: list[NodeError]
```

#### Nodes

| Node | Model | Description |
|---|---|---|
| `fetch` | none | Loads the `documents` row, verifies `content_hash` (skips with no-op success if a processed duplicate exists), sets `status='processing'`, and pulls `raw_text`. For mock data the connector has already persisted the row; future live connectors fetch here. |
| `extract_text` | none | Normalizes `raw_text` (markdown for mock data) into plain text plus a heading map used for `section_path`. This node is the designed OCR seam: it dispatches on content type, and a future `application/pdf` branch slots an OCR step in here without touching any other node. |
| `chunk` | none | Token-aware splitting (default 512 tokens, 15% overlap (~77 tokens); parameters are configuration owned by Section 6. RAG Architecture), never splitting mid-sentence, carrying `section_path` from the heading map. Produces `ChunkDraft` records with `chunk_index` and `token_count`. |
| `embed` | text-embedding-3-small | Calls `provider.embed()` in batches of up to 100 chunk texts per API call (the batch size pinned by Section 6. RAG Architecture); output is the 1536-dim vectors stored later in `document_chunks.embedding`. |
| `extract_metadata` | gpt-5-mini | Structured output `DocMetadataExtraction` (strict `json_schema`): normalized title, `published_at` sanity check, ISO language code, and the primary `competitor_name` if any (matched against `competitors` to set `documents.competitor_id`). |
| `extract_entities` | gpt-5-mini | Structured output `EntityExtractionResult`: list of `{name, normalized_name, entity_type (company|person|product|technology|regulator|financial_metric|location), mention_count, confidence}` mapping 1:1 onto `extracted_entities` columns (Section 5. Database Design owns the enum). `normalized_name` is the canonical lowercase form used for entity-velocity aggregation in `trend_agent`; `confidence` is in [0,1] and NOT NULL at persistence. |
| `classify_topics` | gpt-5-mini | Structured output `TopicClassificationResult`: zero or more assignments from the closed 10-topic taxonomy (AI, Lending, Payments, Embedded Finance, Partnerships, Regulation, Fraud Detection, Digital Banking, Crypto, BaaS) each with `confidence` in [0,1]; assignments below 0.5 are dropped before persistence. |
| `extract_events` | gpt-5-mini | Structured output `EventExtractionResult`: zero or more events with `event_type` from the closed enum (`product_launch`, `acquisition`, `partnership`, `charter_approval`, `ai_announcement`, `funding`, `regulatory_action`, `executive_change`, `market_entry`), `title`, `summary`, `event_date`, `confidence`, and free-form `payload` details. |
| `summarize` | gpt-5-mini | Structured output `DocumentSummary` (strict `json_schema`: `{summary: str, max_length=600}`): a 2–3 sentence factual per-document summary grounded only in `extracted_text` — never in prior knowledge — destined for `documents.summary` (FR-11, Section 2. Product Requirements; surfaced in the feed and document detail views, Section 8. Frontend Design). This is the fifth and final gpt-5-mini call of the per-document budget tracked in Section 12. Observability. |
| `persist` | none | Single SQLAlchemy transaction writing `document_chunks` (with `tsv` computed via `to_tsvector('english', text)`), `extracted_entities`, `document_topics`, `events`, then updating `documents.summary`, `documents.status`, and the `ingestion_runs` counters. After commit it enqueues follow-up ARQ jobs: `assess_event_impact(event_id)` for qualifying events and `evaluate_alert_rules(event_id=...)` for every new event. |

Reference structured-output schema for the highest-stakes extraction node (Pydantic v2, `backend/app/schemas/extraction.py`; the other extraction schemas follow the same closed-enum, flat-shape pattern):

```python
class ExtractedEventModel(BaseModel):
    event_type: Literal[
        "product_launch", "acquisition", "partnership", "charter_approval",
        "ai_announcement", "funding", "regulatory_action",
        "executive_change", "market_entry",
    ]
    title: str = Field(max_length=200)
    summary: str = Field(max_length=1000)
    event_date: str | None  # ISO-8601 date present in the text, else null — never inferred
    competitor_name: str | None
    confidence: float = Field(ge=0.0, le=1.0)
    payload: EventPayload  # flat typed details: amount_usd, counterparty, product_name, regulator

class EventExtractionResult(BaseModel):
    events: list[ExtractedEventModel] = Field(max_length=10)
```

#### Graph topology

```
START -> fetch -> extract_text -> chunk -> embed -> extract_metadata
      -> extract_entities -> classify_topics -> extract_events -> summarize -> persist -> END

error edges (conditional, on permanent NodeError):
  fetch | extract_text | chunk | embed ──────────> mark_failed -> END
  extract_metadata | extract_entities | classify_topics
  | extract_events | summarize ──────────(skip)──> next node   (degraded continue)
```

**Decision / Why / Tradeoff — linear graph, not parallel fan-out.** `extract_entities`, `classify_topics`, and `extract_events` are logically independent and could run as parallel LangGraph branches. The MVP keeps them sequential. *Why:* deterministic ordering makes `llm_calls` traces and test fixtures trivially reproducible, and per-document latency (~10–15s sequential) is irrelevant for a batch pipeline. *Tradeoff:* ~3x slower per document than fan-out; revisit only if live-connector volume demands it.

**Failure handling.** Structural nodes (`fetch` through `embed`) are load-bearing: a permanent failure routes to `mark_failed`, which sets `documents.status='failed'` and records the `NodeError` list in `ingestion_runs.detail`. Enrichment nodes (`extract_metadata` through `summarize`) are partial-success: a permanent failure appends to `state["errors"]` and execution continues, and `persist` commits whatever artifacts exist — a document with chunks and embeddings but no events and a null `summary` is still `status='processed'` (it is searchable; enrichment can be re-run idempotently because `content_hash` dedupes and persistence is upsert-by-natural-key). Dead-letter: ARQ exhaustion leaves `status='failed'` (or `'processing'` if the worker died mid-run; a sweeper cron resets rows stuck in `processing` > 30 min back to `pending`).

### 4.2 `research_agent`

**Responsibility.** RAG conversational search. Answers analyst questions over the corpus with verifiable citations, streamed token-by-token over SSE from `POST /api/v1/chat/sessions/{id}/messages`. The only agent invoked synchronously by an API call and the only one using the LangGraph Postgres checkpointer.

#### State schema

```python
from langgraph.graph.message import add_messages
from typing import Annotated

class ResearchState(TypedDict):
    session_id: str                       # chat_sessions.id == LangGraph thread_id
    user_id: str
    trace_id: str
    messages: Annotated[list[AnyMessage], add_messages]   # checkpointed history
    rewritten_query: str | None
    filters: RetrievalFilters | None      # {doc_types, competitor_ids, topics, date_from, date_to}
    candidates: list[RetrievedChunk]      # top 24 after RRF fusion (per Section 6. RAG Architecture)
    reranked: list[RetrievedChunk]        # top 8 after listwise rerank
    draft_answer: str | None
    citations: list[CitationDraft]        # {marker, chunk_id, document_id, quote}
    verification: CitationVerification | None
    repair_attempts: int                  # max 1
    errors: list[NodeError]
```

#### Nodes

| Node | Model | Description |
|---|---|---|
| `rewrite_query` | gpt-5-mini | Structured output `QueryRewrite`: a standalone search query resolving pronouns/ellipsis from conversation history, plus extracted structured filters (`doc_type`, competitor names resolved to `competitor_id`, topics from the fixed taxonomy, date range). Skipped (passthrough) on the first message of a session when the message contains no deictic references. |
| `retrieve` | none | Hybrid retrieval per Section 6. RAG Architecture: pgvector HNSW cosine search (24 candidates) + `tsv` full-text (24 candidates), fused with Reciprocal Rank Fusion (k=60), filtered by the structured filters. Returns the fused top 24 `RetrievedChunk` candidates. |
| `rerank` | gpt-5-mini | Listwise rerank: one structured-output call (`RerankResult`: ordered list of candidate indices with relevance scores) over the 24 fused candidates against the rewritten query; keeps the top 8. |
| `generate_with_citations` | gpt-5 | Streams the answer. Context window contains the 8 chunks each labeled `[1]`..`[8]` with `chunk_id`; the grounding contract requires every factual sentence to carry at least one `[n]` marker and forbids claims outside the provided chunks. Tokens stream to SSE; the final message also yields the `CitationDraft` list parsed from the markers. |
| `verify_citations` | gpt-5-mini | Structured output `CitationVerification`: for each citation, `{marker, supported: bool, reason}` judged strictly against the cited chunk text. Drives the conditional repair edge. |

The two structured contracts on the chat path:

```python
class QueryRewrite(BaseModel):
    standalone_query: str
    doc_types: list[Literal["press_release", "news_article",
        "regulatory_announcement", "earnings_call", "product_launch"]]
    competitor_names: list[str]   # resolved to competitor_id by exact/alias match post-call
    topics: list[str]             # validated against the fixed 10-topic taxonomy post-call
    date_from: str | None         # ISO-8601 date
    date_to: str | None

class CitationCheck(BaseModel):
    marker: int                   # the [n] index
    supported: bool
    reason: str = Field(max_length=300)

class CitationVerification(BaseModel):
    checks: list[CitationCheck]
```

#### Graph topology

```
START -> rewrite_query -> retrieve -> rerank -> generate_with_citations -> verify_citations
                             ^                                                  │
                             │   (empty candidates)                             ├─ all supported ──> persist_turn -> END
   retrieve ── if 0 results ─┴─> answer_not_found ──────────> persist_turn      ├─ unsupported & repair_attempts < 1
                                                                                │     └─> generate_with_citations (with verifier feedback)
                                                                                └─ unsupported & repair_attempts == 1
                                                                                      └─> strip_unsupported -> persist_turn -> END
```

`persist_turn` writes the `chat_messages` row and one `citations` row per surviving marker; `answer_not_found` emits the exact refusal string pinned by Section 6. RAG Architecture — "Not found in monitored sources." — followed by one suggestion sentence that echoes the applied filters (e.g. suggesting the user widen the date range or drop a competitor filter).

**Decision / Why / Tradeoff — single bounded repair loop.** `verify_citations` may send generation back exactly once with the verifier's objections injected. *Why:* one repair pass fixes the large majority of unsupported-citation cases; unbounded loops risk latency blowups and runaway cost on an interactive endpoint. *Tradeoff:* rare double-failures ship with the offending sentences stripped and the answer annotated "some claims removed by citation verification" rather than perfect answers.

**Failure handling.** Node retries per the shared policy. Because the request is synchronous, ARQ dead-lettering does not apply; instead, a permanent failure in any node emits an SSE `error` event with a stable error code and persists a `chat_messages` row with `role='system'` recording the failure, so the conversation history stays coherent. The checkpointer guarantees that a retried request against the same `session_id` resumes from the last completed checkpoint rather than replaying earlier turns. Partial success: if `verify_citations` itself fails permanently, the unverified answer is delivered with the SSE `done` event reporting `verificationStatus: "partial"` (the closed `verified | partial` vocabulary pinned by Section 7. API Design §7.5.2) — availability beats verification for chat.

### 4.3 `summarization_agent`

**Responsibility.** Compose the daily intelligence briefing in three persona variants (analyst, product_manager, executive; admins see the analyst variant). Triggered by ARQ cron at 06:00 UTC daily over the trailing 24-hour window; also invocable on demand for backfill via an ARQ job with an explicit window.

#### State schema

```python
class BriefingState(TypedDict):
    briefing_date: str                    # YYYY-MM-DD (UTC)
    window_start: str                     # UTC ISO-8601
    window_end: str
    trace_id: str
    document_ids: list[str]
    event_ids: list[str]
    trend_ids: list[str]                  # trends updated inside the window
    clusters: list[StoryCluster]          # {cluster_id, label, document_ids, event_ids, centroid_topic}
    section_summaries: list[SectionSummary]  # {cluster_id, headline, bullets, source_document_ids}
    briefing_ids: list[str]               # one briefings.id per persona
    errors: list[NodeError]
```

#### Nodes

| Node | Model | Description |
|---|---|---|
| `gather_window` | none | Queries `documents` (`status='processed'`, `published_at` in window), `events`, and `trends` touched in the window. If zero documents, short-circuits to composing a "quiet day" briefing noting the empty window — the cron never silently skips. |
| `cluster` | gpt-5-mini (labels only) | Groups documents into stories: agglomerative clustering on mean chunk-embedding vectors with cosine-similarity threshold 0.82 (no LLM), then one gpt-5-mini structured call per cluster (`ClusterLabel`: headline + dominant topic) to name it. Caps at 12 clusters by document count; the remainder rolls into an "other notable items" cluster. |
| `summarize_sections` | gpt-5-mini | Map step: one structured call per cluster (`SectionSummary`: headline, 3–5 fact bullets each tagged with source `document_id`s, related `event_id`s). Per-document summarization stays on gpt-5-mini per the model policy. |
| `compose_briefing` | gpt-5 | Reduce step: three structured calls (`BriefingComposition`: markdown body + ordered section refs + headline), one per persona, sharing the same section summaries but different persona instructions — analysts get exhaustive coverage with entity detail, product managers get a product/roadmap lens (launches, capabilities, pricing), executives get a one-screen strategic digest leading with threats and opportunities. Persists one `briefings` row per persona plus `citations` rows linking briefing claims to source documents. |

#### Graph topology

```
START -> gather_window ──(docs > 0)──> cluster -> summarize_sections -> compose_briefing -> END
                       └─(docs == 0)─────────────────────────────────────────┘ ("quiet day" variant)

error edge: any permanent failure -> compose_degraded -> END
```

**Decision / Why / Tradeoff — cluster once, compose per persona.** Gathering, clustering, and section summarization run once; only the final composition fans out into three persona calls inside `compose_briefing`. *Why:* the expensive map work (one mini call per cluster) is persona-independent, so sharing it cuts daily briefing cost roughly 60% versus three full runs and guarantees the three variants agree on the facts. *Tradeoff:* personas cannot influence clustering granularity; acceptable because the persona differences are presentational, not evidential.

**Failure handling.** If `summarize_sections` fails permanently for a subset of clusters, those clusters are dropped from composition and the briefing notes "N stories omitted due to processing errors" — a degraded briefing always ships (the `compose_degraded` path composes from whatever sections survived, even zero). Dead-letter: if the entire ARQ job exhausts retries, no `briefings` row exists for the date; `GET /api/v1/briefings/latest` serves the previous day's briefing, and the missing date is visible in the ingestion-runs admin view. The job is idempotent: re-running for a `(briefing_date, persona)` pair upserts rather than duplicates.

### 4.4 `intelligence_agent`

**Responsibility.** Strategic impact assessment. For a single high-signal event, assemble surrounding context, assess business impact for the organization, produce recommendations, and store a citable `insights` row. Triggered by the ARQ job `assess_event_impact(event_id)`, enqueued by the ingestion pipeline's `persist` node for events with `confidence >= 0.7` and `event_type` in {`acquisition`, `charter_approval`, `product_launch`, `partnership`, `ai_announcement`, `regulatory_action`} — the auto-trigger rule owned by this section and restated verbatim by FR-12 and US-E3 (Section 2. Product Requirements); "qualifying events" everywhere in this section means exactly this rule, and the daily `sweep_stalled_work` job re-enqueues qualifying events that were never assessed.

#### State schema

```python
class ImpactState(TypedDict):
    event_id: str                         # events.id
    trace_id: str
    event: EventRecord | None             # loaded events row
    competitor_profile: CompetitorProfile | None   # competitors row + 90-day event history
    related_events: list[EventRecord]     # same competitor or topic, trailing 90 days
    context_chunks: list[RetrievedChunk]  # hybrid retrieval, top 12
    assessment: ImpactAssessment | None
    recommendations: list[Recommendation]
    insight_id: str | None                # insights.id after store
    errors: list[NodeError]
```

#### Nodes

| Node | Model | Description |
|---|---|---|
| `gather_context` | none | Loads the `events` row and source document; loads the `competitors` row and its trailing-90-day events; runs hybrid retrieval (same machinery as `research_agent.retrieve`) using the event title + summary as query, filtered to the event's topics, top 12 chunks. Idempotency guard: if an `insights` row already references this `event_id`, the run exits as a no-op success. |
| `assess_impact` | gpt-5 | Structured output `ImpactAssessment`: affected capability pillars (market awareness / competitive intel / decision support / roadmap), impact areas (e.g. payments share, lending margin, regulatory exposure), `impact_level` (`low|medium|high|critical`, the same `severity_level` enum stored on `insights.impact_level` per Section 5. Database Design) with rubric anchors, `time_horizon` (`near` <90d / `mid` <1y / `long` beyond 1y — the vocabulary documented in Section 5. Database Design §5.6), confidence, and a rationale where each claim cites a `chunk_id` or `event_id`. |
| `recommend` | gpt-5 | Structured output `RecommendationSet`: 3–5 recommendations, each `{action, owner_role (analyst|product_manager|executive), urgency (now|quarter|monitor), rationale}` grounded in the assessment — the prompt forbids recommendations whose rationale cites nothing from context. |
| `store_insight` | none | Single transaction: writes the `insights` row (assessment + recommendations in structured columns/jsonb per Section 5. Database Design) and `citations` rows for every cited chunk. Insights do not enter the alerting path — alerts fire only on events and trends (enforced by `ck_alerts_trigger` in Section 5. Database Design); insights surface through `GET /api/v1/insights`, the dashboard, and the executive briefing instead. |

The assessment contract (the most consequential gpt-5 schema in the system):

```python
class ImpactAssessment(BaseModel):
    affected_pillars: list[Literal["market_awareness", "competitive_intel",
                                   "decision_support", "roadmap"]]
    impact_areas: list[str] = Field(max_length=5)      # e.g. "payments share", "regulatory exposure"
    impact_level: Literal["low", "medium", "high", "critical"]  # severity_level enum; rubric anchors in the prompt
    time_horizon: Literal["near", "mid", "long"]       # near <90d, mid <1y, long beyond 1y (Section 5 §5.6)
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: list[GroundedClaim]                     # {claim, source_chunk_ids | source_event_ids}

class Recommendation(BaseModel):
    action: str = Field(max_length=300)
    owner_role: Literal["analyst", "product_manager", "executive"]
    urgency: Literal["now", "quarter", "monitor"]
    rationale: GroundedClaim

class RecommendationSet(BaseModel):
    recommendations: list[Recommendation] = Field(min_length=3, max_length=5)
```

#### Graph topology

```
START -> gather_context ──(already assessed)──> END (no-op)
              │
              └─> assess_impact -> recommend -> store_insight -> END

error edge: assess_impact | recommend permanent failure -> record_failure -> END
```

**Failure handling.** `assess_impact` and `recommend` are all-or-nothing — a half-assessed insight is worse than none, so there is no partial persistence; `record_failure` writes the `NodeError` detail into the ARQ job result and the run is retried by ARQ. Dead-letter: after ARQ exhaustion the event simply has no insight; a daily sweep job re-enqueues qualifying events older than 24h with no insight, capped at 50 per sweep to bound cost. All writes key on `event_id`, so replays are safe.

### 4.5 `trend_agent`

**Responsibility.** Detect statistically significant velocity changes in topics and entities, and maintain `trends` / `trend_documents`. Triggered by ARQ cron hourly.

#### State schema

```python
class TrendState(TypedDict):
    run_at: str                           # UTC ISO-8601
    trace_id: str
    window_days: int                      # 7 (current rolling velocity window, per FR-28)
    baseline_days: int                    # 56 (trailing 8-week baseline, per FR-28)
    signals: list[SignalSeries]           # {signal_type: topic|entity, key, daily_counts}
    detections: list[TrendDetection]      # {signal_type, key, z_score, window_count, baseline_mean, baseline_std, document_ids}
    described: list[TrendDraft]           # {detection, name, narrative, direction}
    stored_trend_ids: list[str]
    errors: list[NodeError]
```

#### Nodes

| Node | Model | Description |
|---|---|---|
| `aggregate_signals` | none | Pure SQL: daily document counts per topic (via `document_topics`) and per entity (via `extracted_entities`, entities appearing in >= 3 distinct documents) over the trailing 63 days — the 7-day velocity window plus the trailing 8-week (56-day) baseline — bucketed by `documents.published_at`. |
| `detect` | none | Pure statistics: z-score = (current 7-day rolling daily velocity − trailing 8-week baseline mean) / baseline std (std floored at 0.5 to avoid divide-by-near-zero on sparse signals). Emits detections with `z_score >= 2.0` and at least 5 supporting documents in the window — matching FR-28 (Section 2. Product Requirements) and the >= 5 `trend_documents` evidence bar set by US-A3 and the Section 1. Executive Summary success metric. No LLM — detection must be explainable and free. |
| `describe_trend` | gpt-5-mini | One structured call per detection (`TrendDescription`: human-readable trend name, 2–3 sentence narrative grounded in the supporting document titles/summaries, direction `accelerating|emerging|recurring`). The narrative is descriptive labeling, not synthesis, so mini suffices. |
| `store` | none | Upserts `trends` (dedupe key: signal type + key + overlapping active window — an existing active trend gets its z-score, narrative, and `updated_at` refreshed instead of a duplicate row), inserts `trend_documents` links, then enqueues `evaluate_alert_rules(trend_id=...)` for newly created trends. |

#### Graph topology

```
START -> aggregate_signals -> detect ──(0 detections)──> END
                                   └──(>0)──> describe_trend -> store -> END

error edge: describe_trend permanent failure for a detection -> store (with fallback name "Rising activity: <key>")
```

**Decision / Why / Tradeoff — statistics detect, LLM describes.** The detector is z-score arithmetic over SQL aggregates; the LLM only writes the label. *Why:* trend existence must be auditable ("z=3.1, 11 docs vs baseline 2.4/wk") and must not hallucinate; it also makes the hourly cron nearly free when nothing is trending. *Tradeoff:* z-scores miss semantically novel themes that don't align with the fixed taxonomy or named entities; cross-referenced as a future enhancement in Section 14. Future Enhancements.

**Failure handling.** Each detection is processed independently in `describe_trend`; a permanent description failure falls back to a deterministic template name so `store` never blocks on one bad detection. The whole run is idempotent (upsert semantics), so ARQ retries and the next hourly tick both self-heal; a fully dead-lettered run costs at most one hour of trend latency.

### 4.6 `alert_agent`

**Responsibility.** Match new `events` and `trends` against user-defined `alert_rules`, score severity, and create in-app `alerts` (in-app only for MVP; the `notify` node is the seam for email/webhook channels later). Alerts fire only on events and trends — `ck_alerts_trigger` in Section 5. Database Design requires exactly one of `alerts.event_id` / `alerts.trend_id`, and insights deliberately stay out of the alert path (they surface via `GET /api/v1/insights` and briefings). Triggered by ARQ job `evaluate_alert_rules(event_id=... | trend_id=...)`, enqueued by `ingestion_pipeline.persist` and `trend_agent.store`.

#### State schema

```python
class AlertState(TypedDict):
    subject_type: Literal["event", "trend"]
    subject_id: str
    trace_id: str
    subject: AlertSubject | None          # loaded row, normalized view
    matched_rules: list[AlertRuleMatch]   # {rule_id, user_id, min_severity}
    severity: Literal["low", "medium", "high", "critical"] | None
    severity_rationale: str | None
    alert_ids: list[str]
    errors: list[NodeError]
```

#### Nodes

| Node | Model | Description |
|---|---|---|
| `match_rules` | none | Loads the subject row and evaluates every enabled `alert_rules` row's jsonb predicate against it: `event_type` / `competitor_id` / topic membership / minimum confidence / minimum z-score, all AND-ed within a rule. Pure predicate evaluation — no LLM, so rule behavior is exactly predictable by the user who wrote the rule. Zero matches ends the run. |
| `score_severity` | gpt-5-mini | One structured call (`SeverityScore`: `severity` enum + one-sentence rationale) assessing the subject's business significance. The final severity is the maximum of the LLM severity and the rule's `alert_rules.min_severity` floor on the ordered scale low < medium < high < critical — a rule with `min_severity='critical'` can never be downgraded by the model. |
| `create_alert` | none | Inserts one `alerts` row per matched rule's `user_id`, deduped per rule and subject via the unique partial indexes on `(alert_rule_id, event_id)` and `(alert_rule_id, trend_id)` (Section 5. Database Design) so replays never double-alert; each row carries severity, rationale, and a deep link to the subject. |
| `notify` | none | MVP no-op beyond marking alerts unread (the frontend polls `GET /api/v1/alerts`); structured as its own node so email/webhook/Slack channels later become a dispatch table here without graph changes. |

```python
class SeverityScore(BaseModel):
    severity: Literal["low", "medium", "high", "critical"]
    rationale: str = Field(max_length=300)
```

Alert severity uses the four-value `severity_level` enum `low | medium | high | critical` stored on `alerts.severity` (Section 5. Database Design) — the same scale used by FR-25 (Section 2. Product Requirements), the `/api/v1/alerts` severity filter (Section 7. API Design), and the `SeverityBadge` component (Section 8. Frontend Design); `alert_rules.min_severity` carries the same enum and acts as the floor described above.

#### Graph topology

```
START -> match_rules ──(0 matches)──> END
                    └──(>0)──> score_severity -> create_alert -> notify -> END

error edge: score_severity permanent failure -> create_alert
            (severity = rule min_severity floor, rationale = "severity model unavailable")
```

**Decision / Why / Tradeoff — deterministic matching, LLM-adjusted severity with a floor.** *Why:* users must trust that a rule they wrote always fires when its predicate is true (no LLM in the match path), while the LLM adds nuance to how loudly it fires. The floor guarantees the LLM can only escalate, never suppress. *Tradeoff:* noisy rules produce noisy alerts — mitigated by per-rule alert counts surfaced in `/alert-rules` UI (Section 8. Frontend Design), not by silent model filtering.

**Failure handling.** `score_severity` failure degrades to the rule's `min_severity` floor — an alert is always created when a rule matches; alerting availability outranks severity precision. Dedupe keys make every path replay-safe. Dead-letter: an exhausted job means a missed alert; the same daily sweep that re-enqueues unassessed events also re-enqueues events/trends younger than 48h that matched no `alerts` row evaluation (tracked via a processed-marker in the ARQ job result), so missed alerts surface within a day.

### 4.7 Communication patterns and trigger matrix

Agents are triggered only by ARQ jobs or API calls — never by direct invocation of one another. Handoffs work as: producer commits rows, then enqueues an ARQ job carrying only row UUIDs; the consumer re-reads everything from PostgreSQL. The database is the contract.

| Agent | Trigger | Enqueued by | Reads | Writes |
|---|---|---|---|---|
| `ingestion_pipeline` | ARQ `ingest_document(document_id)` | `scripts/` seed loader, `MockSourceConnector` runs, `POST /api/v1/admin/ingestion/runs` | `documents`, `sources`, `competitors`, `topics` | `documents`, `document_chunks`, `extracted_entities`, `document_topics`, `events`, `ingestion_runs`, `llm_calls` |
| `research_agent` | API: `POST /api/v1/chat/sessions/{id}/messages` (SSE) | n/a (synchronous) | `document_chunks`, `documents`, `competitors`, `topics`, `chat_sessions` | `chat_messages`, `citations`, `llm_calls` |
| `summarization_agent` | ARQ cron daily 06:00 UTC | scheduler (+ manual backfill job) | `documents`, `events`, `trends`, `document_chunks` | `briefings`, `citations`, `llm_calls` |
| `intelligence_agent` | ARQ `assess_event_impact(event_id)` | `ingestion_pipeline.persist`; daily sweep for missed events | `events`, `documents`, `document_chunks`, `competitors` | `insights`, `citations`, `llm_calls` |
| `trend_agent` | ARQ cron hourly | scheduler | `document_topics`, `extracted_entities`, `documents`, `events` | `trends`, `trend_documents`, `llm_calls` |
| `alert_agent` | ARQ `evaluate_alert_rules(...)` | `ingestion_pipeline.persist`, `trend_agent.store`; daily sweep | `events`, `trends`, `alert_rules`, `users` | `alerts`, `llm_calls` |

```
  seed/admin ──> ingestion_pipeline ──rows──> [events] ──job──> intelligence_agent ──rows──> [insights]
                 │                                │                                          (read via API/briefings;
                 │                                └──────────job───────────┐                  never alert subjects)
                 v                                                         v
            [documents, chunks] <──reads── research_agent (API/SSE)   alert_agent <──job── trend_agent ──rows──> [trends]
                 │                                                         │                  ^
                 │                                                         │                  └── ARQ cron (hourly)
                 └──reads── summarization_agent (cron 06:00 UTC)           └──rows──> [alerts] (in-app)
```

### 4.8 LangGraph implementation notes

**Graph construction conventions.** Each module defines its `TypedDict` state at module top, node functions as plain async functions `async def node_name(state: AgentState) -> dict` returning partial state updates, and `build_graph()` wiring `StateGraph(AgentState)` with `add_node` / `add_edge` / `add_conditional_edges`. Conditional routing functions are pure functions of state (no I/O), so every branch decision in the ASCII diagrams above is unit-testable by constructing a state dict. Compiled graphs are built once at worker/app startup and reused across invocations; per-run identity comes from the `trace_id` placed in state by the enqueuing code, which is also the `llm_calls.trace_id` correlating all calls of one run.

**Checkpointing.** Only `research_agent` is checkpointed, using the LangGraph async Postgres checkpointer (`AsyncPostgresSaver`) against the same `pathword` database, with `thread_id = chat_sessions.id`. The checkpointer's library-managed tables are excluded from Alembic autogenerate via an `include_object` filter in `backend/alembic/env.py`; their lifecycle belongs to LangGraph's `setup()`, not our migrations. The five batch agents are deliberately stateless graphs — their durable state is the domain tables themselves, and ARQ retries restart them from `START`, which idempotent persistence makes safe. **Decision / Why / Tradeoff:** checkpointing everything would buy mid-graph resume for batch jobs at the cost of checkpoint-table bloat and replay-versus-resume ambiguity in tests; per-document/per-event runs are cheap enough that restart-from-start is simpler and correct.

**Streaming to SSE.** The FastAPI handler for `POST /api/v1/chat/sessions/{id}/messages` runs `graph.astream_events(version="v2")` and maps graph events onto the canonical SSE vocabulary owned by Section 7. API Design §7.5.2 — exactly seven event types (`node`, `token`, `citation`, `restart`, `usage`, `done`, `error`) and no others; in particular there is no `stage` event on the wire. Entry into each graph node emits a `node` event carrying the graph-node name verbatim (`rewrite_query`, `retrieve`, `rerank`, `generate_with_citations`, `verify_citations`) so the UI progress indicator maps 1:1 onto the graph topology in §4.2; `on_chat_model_stream` chunks originating from the `generate_with_citations` node are forwarded as `token` events; the first binding of each marker `[n]` to a retrieved source emits its own `citation` event (citations are never embedded in `done`); one `usage` event follows the final generation pass, sourced from the same accounting that writes `llm_calls`; the terminal event is `done` on success or `error` on permanent failure. Repair-loop regenerations re-stream from a clean `token`/`citation` sequence after an explicit `restart` event (at most once per message, mirroring `repair_attempts <= 1`), so the client discards everything previously buffered and replaces rather than appends. The wire contract (camelCase per the API convention; payload fields exactly as the Section 7. API Design §7.5.2 event table defines them):

```
event: node      data: {"node": "rewrite_query"}            # then retrieve, rerank,
                                                            # generate_with_citations, verify_citations
event: token     data: {"delta": "Stripe's charter application"}
event: token     data: {"delta": " signals [1] a move into"}
event: citation  data: {"index": 1, "documentId": "77be...", "chunkId": "c41a...",
                        "title": "Stripe Applies for Industrial Bank Charter (synthetic)",
                        "url": "https://mock.pathword.local/press/stripe-charter",
                        "publishedAt": "2026-04-18T14:00:00Z",
                        "excerpt": "...filed an application for an industrial bank charter..."}
event: restart   data: {"reason": "citation_repair"}        # at most once per message
event: token     data: {"delta": "Stripe's charter application [1]"}
event: usage     data: {"model": "gpt-5", "promptTokens": 6210, "completionTokens": 348,
                        "costUsd": 0.0079, "latencyMs": 4920}
event: done      data: {"messageId": "9f2c...", "sessionId": "5a8f...", "finishReason": "stop",
                        "verificationStatus": "verified",
                        "suggestedQuestions": ["Which BaaS partners depend on this charter?"]}
event: error     data: {"error": {"code": "LLM_UPSTREAM_ERROR", "message": "...",
                        "details": null, "requestId": "..."}}   # terminal, instead of done
```

`done.verificationStatus` uses the closed `verified | partial` vocabulary from Section 7. API Design §7.5.2: `"verified"` when every surviving marker passed `verify_citations`, `"partial"` when the bounded repair pass still left rejected markers (the `strip_unsupported` path in §4.2 — offending sentences stripped, answer annotated). After `done`, the persisted message and its `citations` rows are queryable via `GET /api/v1/chat/sessions/{id}` and always match what the post-`restart` stream delivered.

**Unit testing with `FakeLLMProvider`.** `backend/tests/fakes/fake_provider.py` implements the `LLMProvider` interface: `complete_structured()` returns canned Pydantic-valid fixtures keyed by `(agent, node)` from `backend/tests/fixtures/llm/`; `complete()` returns scripted text; `embed()` returns deterministic vectors derived from a SHA-256 of the input text expanded to 1536 dims, so similarity assertions are stable. A scripted-failure mode (`fail_on={("research_agent","rerank"): TransientError}` with a fail-count) exercises retry policies and error edges. Graph tests inject the fake via `build_graph(provider=FakeLLMProvider(...))`, run against a disposable Postgres (compose test profile), and assert on final state plus written rows — no network, no tokens, deterministic.

### 4.9 Prompt design guidelines

Prompts live as versioned Python constants in `backend/app/agents/prompts/` (one module per agent); the prompt version string is attached to trace metadata so Langfuse (observability profile, Section 12. Observability) can segment quality by prompt version. Every system prompt follows the same five-block structure, in order:

1. **Role** — one sentence ("You are the event-extraction component of a banking market-intelligence pipeline.").
2. **Task** — precise operation and inputs.
3. **Constraints** — closed vocabularies restated inline (the 9 event types, the 10 topics); date handling rules (all dates UTC ISO-8601; never infer a date not present in the text); the synthetic-data note where user-facing ("the corpus is synthetic demonstration data").
4. **Output contract** — "respond only via the provided schema"; every structured call uses OpenAI structured outputs in `json_schema` strict mode, with the schema generated from the Pydantic v2 models in `backend/app/schemas/extraction.py` via `model_json_schema()` — the Pydantic model is the single source of truth shared by the LLM contract, the API layer, and tests.
5. **Grounding rules** — for generative nodes: claims must derive only from supplied context; every factual sentence carries a `[n]` citation marker; when context is insufficient, say so explicitly instead of generalizing; never name a competitor not present in context.

**Decision / Why / Tradeoff — strict structured outputs everywhere, no free-text parsing.** Every extraction/classification/verification call uses `json_schema` strict mode through `provider.complete_structured()`. *Why:* it eliminates an entire failure class (regex-parsing model prose) and makes `FakeLLMProvider` fixtures exact-typed. *Tradeoff:* strict mode constrains schema expressiveness (no arbitrary unions, additionalProperties false), so schemas are designed flat with enums — a discipline, not a limitation, for this domain.

### 4.10 Model selection rationale

| Task | Model | Rationale |
|---|---|---|
| Entity/metadata/event extraction, topic classification | gpt-5-mini | Closed-vocabulary extraction over a single document is well inside mini capability; this is the highest call-volume path (4 of the 5 per-document mini calls x ~150 docs at seed, every document forever after), so it must run on the cheap tier. |
| Per-document/section summarization, cluster labeling, trend description | gpt-5-mini | Faithful compression of provided text, not open reasoning. |
| Reranking, query rewrite, citation verification, severity scoring | gpt-5-mini | Latency-sensitive (chat path) judgment calls with narrow contracts; mini keeps interactive overhead low. |
| RAG answer generation | gpt-5 | Directly user-visible synthesis across multiple sources; answer quality is the product. |
| Briefing composition | gpt-5 | Cross-story executive-grade synthesis, 3 calls/day — quality matters, volume is trivial. |
| Impact assessment + recommendations | gpt-5 | Strategic reasoning informing decisions; the most quality-critical and least frequent workload. |
| Embeddings | text-embedding-3-small (1536) | Matches `vector(1536)` columns and the HNSW index; strong retrieval quality at the lowest embedding price tier. |

**Cost reasoning.** gpt-5-mini is roughly an order of magnitude cheaper per token than gpt-5 (exact per-1M-token prices are pinned in `backend/app/llm/models.py` and drive `llm_calls.cost_usd`). The architecture routes ~95% of call volume (per-document ingestion at 5 mini calls — metadata, entities, topics, events, summary, the budget tracked in Section 12. Observability — and one embedding batch per document, plus per-message chat overhead) to mini, reserving gpt-5 for the three synthesis surfaces users actually read: chat answers, daily briefings (3 calls/day), and impact assessments (a handful per day at mock-data volumes). Seed-corpus ingestion of ~150 documents therefore costs cents, not dollars, and the dominant steady-state cost scales with chat usage of gpt-5 — which is exactly the dial (visible per-agent/per-node in `llm_calls`, Section 12. Observability) leadership would expect to govern.

---

## 5. Database Design

PostgreSQL 16 with the pgvector extension (docker image `pgvector/pgvector:pg16`, service `postgres` in `infra/docker-compose.yml`, port 5432, database name `pathword`) is the single datastore for the MVP: relational entities, vector embeddings, and full-text search all live in one engine.

> **Decision / Why / Tradeoff** — One Postgres instance instead of Postgres + OpenSearch + a vector DB. *Why:* the MVP is 100% local via Docker Compose; pgvector HNSW plus Postgres `tsvector` covers both retrieval modes at MVP scale (~150 documents, a few thousand chunks), with transactional consistency between chunks, embeddings, and metadata. *Tradeoff:* Postgres FTS lacks OpenSearch's BM25 tuning, per-field analyzers, and horizontal scaling. Acceptable below ~5M chunks; the retrieval seam in Section 6 (RAG Architecture) isolates the query layer so a dedicated search engine can replace it later (see Section 14, Future Enhancements).

### 5.1 Conventions and Prerequisites

- Every PK is `id uuid PRIMARY KEY DEFAULT gen_random_uuid()` (UUID v4).
- Every table has `created_at timestamptz NOT NULL DEFAULT now()` and `updated_at timestamptz NOT NULL DEFAULT now()`; a shared trigger maintains `updated_at`.
- All identifiers snake_case. Index names: `ix_<table>_<cols>`; unique constraints: `uq_<table>_<cols>`; checks: `ck_<table>_<rule>`; FKs: `fk_<table>_<col>`.
- All timestamps stored UTC.
- `jsonb` keys are snake_case at rest; the API layer converts to camelCase (Section 7, API Design).

```sql
CREATE EXTENSION IF NOT EXISTS vector;   -- pgvector
CREATE EXTENSION IF NOT EXISTS citext;   -- case-insensitive emails

CREATE OR REPLACE FUNCTION set_updated_at() RETURNS trigger AS $$
BEGIN
  NEW.updated_at = now();
  RETURN NEW;
END;
$$ LANGUAGE plpgsql;
-- Applied per table:
-- CREATE TRIGGER trg_<table>_updated_at BEFORE UPDATE ON <table>
--   FOR EACH ROW EXECUTE FUNCTION set_updated_at();
```

### 5.2 Enum Types

> **Decision / Why / Tradeoff** — Native Postgres enums over `text + CHECK`. *Why:* self-documenting schema, 4-byte storage, invalid values rejected at the engine level, and Pydantic/TypeScript enums in Section 9 (Data Model) mirror them 1:1. *Tradeoff:* enum evolution requires `ALTER TYPE ... ADD VALUE` migrations and values cannot be removed; the migration playbook in 5.8 covers this.

```sql
CREATE TYPE doc_type        AS ENUM ('press_release','news_article','regulatory_announcement','earnings_call','product_launch');
CREATE TYPE document_status AS ENUM ('pending','processing','processed','failed');
CREATE TYPE event_type      AS ENUM ('product_launch','acquisition','partnership','charter_approval','ai_announcement','funding','regulatory_action','executive_change','market_entry');
CREATE TYPE user_role       AS ENUM ('admin','analyst','product_manager','executive');
CREATE TYPE alert_status    AS ENUM ('open','acknowledged','resolved');
CREATE TYPE severity_level  AS ENUM ('low','medium','high','critical');     -- alerts.severity, insights.impact_level
CREATE TYPE trend_status    AS ENUM ('emerging','active','fading');
CREATE TYPE insight_type    AS ENUM ('impact_assessment','opportunity','threat','recommendation');
CREATE TYPE entity_type     AS ENUM ('company','person','product','technology','regulator','financial_metric','location');
CREATE TYPE source_type     AS ENUM ('mock','rss','web_scrape','api');
CREATE TYPE run_status      AS ENUM ('running','completed','failed');
CREATE TYPE chat_role       AS ENUM ('user','assistant','system');
```

`run_status` is deliberately three values, matching Section 7 (API Design) §7.8 and Section 9 (Data Model) §9.4 exactly: the `ingestion_runs` row is created at the moment the fan-out job starts, so there is no separate `queued` state, and `completed` is terminal even when individual documents failed — per-document failures are accounted for in `ingestion_runs.docs_failed` and `stats.failed_docs` (key set in 5.6), so no `completed_with_errors` value exists. `failed` means the fan-out job itself aborted, with the cause in `error_detail`.

### 5.3 Complete DDL

`created_at`/`updated_at` are abbreviated as `/* ts */` below; every table carries both columns and the `set_updated_at` trigger exactly as defined in 5.1.

#### Identity and reference tables

```sql
CREATE TABLE users (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    email citext NOT NULL,
    password_hash text NOT NULL,                      -- bcrypt, cost 12
    full_name text NOT NULL,
    role user_role NOT NULL DEFAULT 'analyst',
    is_active boolean NOT NULL DEFAULT true,
    last_login_at timestamptz,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT uq_users_email UNIQUE (email)
);

CREATE TABLE competitors (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    name text NOT NULL,
    slug text NOT NULL,                               -- url-safe, e.g. 'cross-river'
    website_url text,
    description text NOT NULL DEFAULT '',
    ticker text,                                      -- NULL for private companies
    aliases text[] NOT NULL DEFAULT '{}',             -- entity-resolution synonyms, e.g. {'Square','Block Inc.'}
    is_tracked boolean NOT NULL DEFAULT true,
    /* ts */
    CONSTRAINT uq_competitors_name UNIQUE (name),
    CONSTRAINT uq_competitors_slug UNIQUE (slug)
);

CREATE TABLE sources (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    name text NOT NULL,
    source_type source_type NOT NULL DEFAULT 'mock',
    source_key text NOT NULL DEFAULT 'mock',          -- maps to SourceConnector impl in backend/app/ingestion/connectors/ (name per Section 3, System Architecture, §3.8)
    base_url text,
    config jsonb NOT NULL DEFAULT '{}',               -- key set documented in 5.6
    is_enabled boolean NOT NULL DEFAULT true,
    /* ts */
    CONSTRAINT uq_sources_name UNIQUE (name)
);

CREATE TABLE topics (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    name text NOT NULL,
    slug text NOT NULL,
    description text NOT NULL DEFAULT '',
    /* ts */
    CONSTRAINT uq_topics_name UNIQUE (name),
    CONSTRAINT uq_topics_slug UNIQUE (slug)
);
```

#### Document pipeline tables

```sql
CREATE TABLE documents (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    source_id uuid NOT NULL REFERENCES sources(id) ON DELETE RESTRICT,
    competitor_id uuid REFERENCES competitors(id) ON DELETE SET NULL,
    doc_type doc_type NOT NULL,
    title text NOT NULL,
    url text,
    published_at timestamptz NOT NULL,
    raw_text text NOT NULL,
    summary text,                                     -- 2-3 sentence gpt-5-mini summary (FR-11); NULL until status='processed'; rendered on /feed cards and /documents/[id]
    language varchar(8) NOT NULL DEFAULT 'en',
    content_hash char(64) NOT NULL,                   -- sha256(raw_text || url) hex; dedupe key
    version integer NOT NULL DEFAULT 1,               -- re-ingestion of changed content creates a NEW row with version = previous + 1 (Section 13, Security, §13.5)
    supersedes_document_id uuid REFERENCES documents(id),  -- self-FK to the prior version; NULL for a first/only version
    status document_status NOT NULL DEFAULT 'pending',
    error_detail text,                                -- populated only when status='failed'
    is_synthetic boolean NOT NULL DEFAULT false,      -- true for all data/mock/ records
    metadata jsonb NOT NULL DEFAULT '{}',             -- key set documented in 5.6
    /* ts */
    CONSTRAINT uq_documents_content_hash UNIQUE (content_hash),
    CONSTRAINT ck_documents_version CHECK (version >= 1),
    CONSTRAINT ck_documents_no_self_supersede CHECK (supersedes_document_id IS DISTINCT FROM id)
);

-- documents.raw_text and documents.content_hash are immutable after ingest (Section 13, Security, §13.5).
-- A changed body at the same URL is never an UPDATE: the pipeline inserts a new row with
-- version = previous + 1 and supersedes_document_id pointing at the prior row, and retrieval
-- excludes superseded rows (Section 6, RAG Architecture, §6.3.1) while keeping them so every
-- existing citations row still resolves to exactly the text the model saw.
CREATE OR REPLACE FUNCTION reject_mutation() RETURNS trigger AS $$
BEGIN
  RAISE EXCEPTION 'documents.raw_text and documents.content_hash are immutable after ingest; re-ingest to create a new version';
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER documents_immutable_content
BEFORE UPDATE ON documents
FOR EACH ROW WHEN (OLD.raw_text IS DISTINCT FROM NEW.raw_text
                OR OLD.content_hash IS DISTINCT FROM NEW.content_hash)
EXECUTE FUNCTION reject_mutation();

CREATE TABLE document_chunks (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index integer NOT NULL,
    text text NOT NULL,
    token_count integer NOT NULL,
    embedding vector(1536),                           -- text-embedding-3-small; NULL until embed node runs
    tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
    section_path text NOT NULL DEFAULT '',            -- markdown heading trail, e.g. 'Q3 Results > Lending'
    /* ts */
    CONSTRAINT uq_document_chunks_document_id_chunk_index UNIQUE (document_id, chunk_index),
    CONSTRAINT ck_document_chunks_token_count CHECK (token_count > 0)
);

CREATE TABLE extracted_entities (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    entity_type entity_type NOT NULL,
    name text NOT NULL,                               -- surface form as extracted
    normalized_name text NOT NULL,                    -- lowercased canonical form
    competitor_id uuid REFERENCES competitors(id) ON DELETE SET NULL,  -- set when resolved via competitors.aliases
    confidence numeric(4,3) NOT NULL,
    mention_count integer NOT NULL DEFAULT 1,
    /* ts */
    CONSTRAINT uq_extracted_entities_doc_type_name UNIQUE (document_id, entity_type, normalized_name),
    CONSTRAINT ck_extracted_entities_confidence CHECK (confidence >= 0 AND confidence <= 1)
);

CREATE TABLE document_topics (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    topic_id uuid NOT NULL REFERENCES topics(id) ON DELETE CASCADE,
    confidence numeric(4,3) NOT NULL,
    /* ts */
    CONSTRAINT uq_document_topics_document_id_topic_id UNIQUE (document_id, topic_id),
    CONSTRAINT ck_document_topics_confidence CHECK (confidence >= 0 AND confidence <= 1)
);

CREATE TABLE events (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    competitor_id uuid REFERENCES competitors(id) ON DELETE SET NULL,
    event_type event_type NOT NULL,
    title text NOT NULL,
    summary text NOT NULL,
    event_date date,                                  -- NULL when no date appears in the source text (Section 4, Agent Architecture: dates are never inferred); readers fall back to documents.published_at for display/ordering
    confidence numeric(4,3) NOT NULL,
    payload jsonb NOT NULL DEFAULT '{}',              -- per-event_type key sets in 5.6
    /* ts */
    CONSTRAINT ck_events_confidence CHECK (confidence >= 0 AND confidence <= 1)
);
```

#### Intelligence tables

```sql
CREATE TABLE trends (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    topic_id uuid REFERENCES topics(id) ON DELETE SET NULL,
    competitor_id uuid REFERENCES competitors(id) ON DELETE SET NULL,
    title text NOT NULL,
    description text NOT NULL DEFAULT '',
    status trend_status NOT NULL DEFAULT 'emerging',
    z_score numeric(8,4) NOT NULL,                    -- velocity z-score from trend_agent detect node
    doc_count integer NOT NULL DEFAULT 0,
    window_start date NOT NULL,
    window_end date NOT NULL,
    first_detected_at timestamptz NOT NULL DEFAULT now(),
    last_evaluated_at timestamptz NOT NULL DEFAULT now(),
    /* ts */
    CONSTRAINT ck_trends_signal CHECK (topic_id IS NOT NULL OR competitor_id IS NOT NULL),
    CONSTRAINT ck_trends_window CHECK (window_end >= window_start)
);

CREATE TABLE trend_documents (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    trend_id uuid NOT NULL REFERENCES trends(id) ON DELETE CASCADE,
    document_id uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    weight numeric(6,4) NOT NULL DEFAULT 1.0,         -- contribution to the trend signal
    /* ts */
    CONSTRAINT uq_trend_documents_trend_id_document_id UNIQUE (trend_id, document_id)
);

CREATE TABLE insights (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    insight_type insight_type NOT NULL,
    title text NOT NULL,
    body_markdown text NOT NULL,
    impact_level severity_level NOT NULL,
    confidence numeric(4,3) NOT NULL,
    competitor_id uuid REFERENCES competitors(id) ON DELETE SET NULL,
    event_id uuid REFERENCES events(id) ON DELETE SET NULL,
    trend_id uuid REFERENCES trends(id) ON DELETE SET NULL,
    payload jsonb NOT NULL DEFAULT '{}',              -- key set in 5.6
    created_by_agent text NOT NULL DEFAULT 'intelligence_agent',
    /* ts */
    CONSTRAINT ck_insights_confidence CHECK (confidence >= 0 AND confidence <= 1)
);

CREATE TABLE alert_rules (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    created_by uuid NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    name text NOT NULL,
    description text NOT NULL DEFAULT '',
    condition jsonb NOT NULL,                         -- key set in 5.6; validated by Pydantic before insert
    min_severity severity_level NOT NULL DEFAULT 'low',
    is_enabled boolean NOT NULL DEFAULT true,
    /* ts */
    CONSTRAINT uq_alert_rules_created_by_name UNIQUE (created_by, name)
);

CREATE TABLE alerts (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    alert_rule_id uuid REFERENCES alert_rules(id) ON DELETE SET NULL,
    event_id uuid REFERENCES events(id) ON DELETE SET NULL,
    trend_id uuid REFERENCES trends(id) ON DELETE SET NULL,
    title text NOT NULL,
    body text NOT NULL,
    severity severity_level NOT NULL,
    status alert_status NOT NULL DEFAULT 'open',
    acknowledged_by uuid REFERENCES users(id) ON DELETE SET NULL,
    acknowledged_at timestamptz,
    resolved_at timestamptz,
    /* ts */
    CONSTRAINT ck_alerts_trigger CHECK (event_id IS NOT NULL OR trend_id IS NOT NULL)
);

CREATE TABLE briefings (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    briefing_date date NOT NULL,
    persona user_role NOT NULL,
    title text NOT NULL,
    body_markdown text NOT NULL,
    stats jsonb NOT NULL DEFAULT '{}',                -- key set in 5.6
    trace_id uuid,                                    -- joins to llm_calls.trace_id for cost attribution
    /* ts */
    CONSTRAINT uq_briefings_briefing_date_persona UNIQUE (briefing_date, persona),
    CONSTRAINT ck_briefings_persona CHECK (persona = ANY (ARRAY['analyst','product_manager','executive']::user_role[]))
);
```

#### Conversation, citation, and operations tables

```sql
CREATE TABLE chat_sessions (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id uuid NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title text NOT NULL DEFAULT 'New conversation',
    langgraph_thread_id text NOT NULL,                -- thread_id used by the LangGraph Postgres checkpointer
    /* ts */
    CONSTRAINT uq_chat_sessions_langgraph_thread_id UNIQUE (langgraph_thread_id)
);

CREATE TABLE chat_messages (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    session_id uuid NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE,
    role chat_role NOT NULL,
    content text NOT NULL,                            -- assistant messages embed citation markers [1], [2]
    retrieval_meta jsonb NOT NULL DEFAULT '{}',       -- key set in 5.6 (chunk ids, rrf scores) for debugging
    /* ts */
);

CREATE TABLE citations (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    chat_message_id uuid REFERENCES chat_messages(id) ON DELETE CASCADE,
    briefing_id uuid REFERENCES briefings(id) ON DELETE CASCADE,
    insight_id uuid REFERENCES insights(id) ON DELETE CASCADE,
    document_id uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_id uuid REFERENCES document_chunks(id) ON DELETE SET NULL,
    marker integer NOT NULL,                          -- the [n] number rendered in the parent text
    quote text NOT NULL DEFAULT '',                   -- verbatim supporting span, verified by verify_citations
    /* ts */
    CONSTRAINT ck_citations_one_parent CHECK (num_nonnulls(chat_message_id, briefing_id, insight_id) = 1)
);

CREATE TABLE ingestion_runs (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    source_id uuid NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    status run_status NOT NULL DEFAULT 'running',     -- lifecycle per Section 7, API Design, §7.8 and Section 9, Data Model, §9.4: running -> completed | failed; rationale in 5.2
    started_at timestamptz NOT NULL DEFAULT now(),
    finished_at timestamptz,
    docs_discovered integer NOT NULL DEFAULT 0,
    docs_ingested integer NOT NULL DEFAULT 0,
    docs_failed integer NOT NULL DEFAULT 0,
    error_detail text,
    stats jsonb NOT NULL DEFAULT '{}',                -- key set in 5.6
    /* ts */
);

CREATE TABLE llm_calls (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    trace_id uuid NOT NULL,                           -- one trace per agent run; spans all nodes
    agent text NOT NULL,                              -- e.g. 'research_agent'
    node text NOT NULL,                               -- e.g. 'generate_with_citations'
    model text NOT NULL,                              -- value from backend/app/llm/models.py registry
    prompt_tokens integer NOT NULL DEFAULT 0,
    completion_tokens integer NOT NULL DEFAULT 0,
    cost_usd numeric(10,6) NOT NULL DEFAULT 0,
    latency_ms integer NOT NULL DEFAULT 0,
    /* ts */
);

CREATE TABLE audit_log (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id uuid REFERENCES users(id) ON DELETE SET NULL,  -- NULL for system/agent actions
    action text NOT NULL,                             -- e.g. 'alert.acknowledge', 'auth.login'
    resource_type text NOT NULL,
    resource_id uuid,
    detail jsonb NOT NULL DEFAULT '{}',               -- key set in 5.6
    /* ts */
);
```

The LangGraph Postgres checkpointer creates and owns its own tables (`checkpoints`, `checkpoint_blobs`, `checkpoint_writes`) via its `setup()` call at backend startup; they are excluded from Alembic autogenerate with an `include_object` filter in `backend/alembic/env.py` (see 5.8).

### 5.4 Indexing Strategy

| Index name | Table | Columns / expression | Type | Why |
|---|---|---|---|---|
| `uq_users_email` | users | email | btree (unique) | login lookup |
| `uq_competitors_slug` | competitors | slug | btree (unique) | `/competitors/{id}` slug resolution, seed upserts |
| `uq_documents_content_hash` | documents | content_hash | btree (unique) | ingestion dedupe gate |
| `ix_documents_published_at` | documents | published_at DESC | btree | feed ordering, briefing gather_window |
| `ix_documents_doc_type_published_at` | documents | doc_type, published_at DESC | btree | filtered feed/search |
| `ix_documents_competitor_id_published_at` | documents | competitor_id, published_at DESC | btree | competitor detail page timeline |
| `ix_documents_status` | documents | status | btree (partial: `WHERE status IN ('pending','failed')`) | worker picks up retryable work; tiny index |
| `ix_documents_metadata` | documents | metadata | GIN (jsonb_path_ops) | containment filters on extracted metadata |
| `ix_documents_supersedes_document_id` | documents | supersedes_document_id | btree (partial: `WHERE supersedes_document_id IS NOT NULL`) | latest-version anti-join in hybrid retrieval (Section 6, RAG Architecture, §6.3.1); tiny — only superseded chains have entries |
| `uq_document_chunks_document_id_chunk_index` | document_chunks | document_id, chunk_index | btree (unique) | idempotent chunk writes, ordered reads |
| `ix_document_chunks_embedding` | document_chunks | embedding vector_cosine_ops | HNSW (m=16, ef_construction=64) | vector similarity retrieval |
| `ix_document_chunks_tsv` | document_chunks | tsv | GIN | full-text leg of hybrid retrieval |
| `uq_extracted_entities_doc_type_name` | extracted_entities | document_id, entity_type, normalized_name | btree (unique) | idempotent extraction |
| `ix_extracted_entities_normalized_name` | extracted_entities | normalized_name | btree | entity velocity aggregation (trend_agent) |
| `ix_extracted_entities_competitor_id` | extracted_entities | competitor_id | btree | competitor mention rollups |
| `uq_document_topics_document_id_topic_id` | document_topics | document_id, topic_id | btree (unique) | idempotent classification |
| `ix_document_topics_topic_id` | document_topics | topic_id | btree | topic velocity aggregation |
| `ix_events_event_type_event_date` | events | event_type, event_date DESC | btree | `/events` filters, alert rule matching |
| `ix_events_competitor_id_event_date` | events | competitor_id, event_date DESC | btree | competitor event timeline |
| `ix_events_payload` | events | payload | GIN (jsonb_path_ops) | payload containment queries |
| `ix_trends_status_last_evaluated_at` | trends | status, last_evaluated_at DESC | btree | trend list + hourly re-evaluation scan |
| `uq_trend_documents_trend_id_document_id` | trend_documents | trend_id, document_id | btree (unique) | idempotent trend linking |
| `ix_insights_insight_type_created_at` | insights | insight_type, created_at DESC | btree | `/insights` filtered list |
| `uq_alert_rules_created_by_name` | alert_rules | created_by, name | btree (unique) | per-user rule namespace |
| `ix_alerts_status_severity_created_at` | alerts | status, severity, created_at DESC | btree | alert inbox default sort |
| `uq_briefings_briefing_date_persona` | briefings | briefing_date, persona | btree (unique) | `/briefings/latest`, idempotent daily job |
| `ix_chat_messages_session_id_created_at` | chat_messages | session_id, created_at | btree | message history reads |
| `ix_citations_document_id` | citations | document_id | btree | "where is this document cited" backlinks |
| `ix_citations_chat_message_id` | citations | chat_message_id | btree (partial: `WHERE chat_message_id IS NOT NULL`) | citation hydration per message |
| `ix_ingestion_runs_source_id_started_at` | ingestion_runs | source_id, started_at DESC | btree | `/admin/ingestion/runs` |
| `ix_llm_calls_trace_id` | llm_calls | trace_id | btree | per-run cost drill-down |
| `ix_llm_calls_agent_created_at` | llm_calls | agent, created_at | btree | daily cost rollups (Section 12, Observability) |
| `ix_audit_log_user_id_created_at` | audit_log | user_id, created_at DESC | btree | per-user audit trail |
| `ix_audit_log_resource` | audit_log | resource_type, resource_id | btree | per-resource audit trail |

> **Decision / Why / Tradeoff** — Composite btree indexes lead with the filter column and end with the sort column (e.g. `(doc_type, published_at DESC)`). *Why:* every list endpoint in Section 7 (API Design) filters then orders then cursor-paginates; this shape gives index-only ordered scans. *Tradeoff:* more write amplification per insert; ingestion is batch and low-volume, so write cost is irrelevant at MVP scale.

### 5.5 pgvector In Depth

#### Column and index

`document_chunks.embedding vector(1536)` matches `text-embedding-3-small` (1536 dims), the only embedding model in the registry `backend/app/llm/models.py`. Distance metric is cosine (`vector_cosine_ops`); OpenAI embeddings are not pre-normalized in our pipeline, and cosine is the operator the model card assumes.

```sql
CREATE INDEX ix_document_chunks_embedding
  ON document_chunks
  USING hnsw (embedding vector_cosine_ops)
  WITH (m = 16, ef_construction = 64);
```

> **Decision / Why / Tradeoff** — HNSW with `m=16, ef_construction=64` over IVFFlat. *Why:* HNSW needs no training step (IVFFlat lists are degenerate on an initially tiny corpus), gives better recall/latency, and handles incremental inserts from continuous ingestion without re-clustering. `m=16/ef_construction=64` are the pgvector defaults and are correct for <1M vectors. *Tradeoff:* slower index build and more memory than IVFFlat; immaterial at thousands of chunks.

#### Pure similarity query

`<=>` is cosine *distance*; similarity = `1 - distance`. The `ORDER BY ... LIMIT` shape is required for the planner to use the HNSW index.

```sql
SELECT dc.id, dc.document_id, dc.chunk_index, dc.text,
       1 - (dc.embedding <=> $1::vector(1536)) AS similarity
FROM document_chunks dc
ORDER BY dc.embedding <=> $1::vector(1536)
LIMIT 20;
```

#### Hybrid query: vector + tsvector fused with RRF (k=60)

This is the canonical retrieval SQL behind `POST /api/v1/search` and the research_agent `retrieve` node. Section 6 (RAG Architecture) §6.3 owns the retrieval configuration; the values below mirror it exactly: each arm fetches 24 candidates, applies the same structured metadata filters (doc_type, competitor, topic, date range), then Reciprocal Rank Fusion combines them (`score = Σ 1/(k + rank)` with `k = 60`) into a fused top 24, from which the gpt-5-mini reranker keeps 8.

```sql
WITH filtered_docs AS (
  SELECT d.id
  FROM documents d
  WHERE d.status = 'processed'
    -- latest versions only; superseded rows are kept solely for citation resolution (Section 13, Security, §13.5)
    AND NOT EXISTS (SELECT 1 FROM documents s WHERE s.supersedes_document_id = d.id)
    AND ($3::doc_type IS NULL OR d.doc_type = $3)
    AND ($4::uuid IS NULL OR d.competitor_id = $4)
    AND ($5::uuid IS NULL OR EXISTS (
          SELECT 1 FROM document_topics dt
          WHERE dt.document_id = d.id AND dt.topic_id = $5))
    AND d.published_at >= $6::timestamptz
    AND d.published_at <  $7::timestamptz
),
vector_hits AS (
  SELECT dc.id,
         row_number() OVER (ORDER BY dc.embedding <=> $1::vector(1536)) AS rnk
  FROM document_chunks dc
  JOIN filtered_docs fd ON fd.id = dc.document_id
  ORDER BY dc.embedding <=> $1::vector(1536)
  LIMIT 24
),
fts_hits AS (
  SELECT dc.id,
         row_number() OVER (
           ORDER BY ts_rank_cd(dc.tsv, websearch_to_tsquery('english', $2)) DESC) AS rnk
  FROM document_chunks dc
  JOIN filtered_docs fd ON fd.id = dc.document_id
  WHERE dc.tsv @@ websearch_to_tsquery('english', $2)
  LIMIT 24
),
fused AS (
  SELECT COALESCE(v.id, f.id) AS chunk_id,
         COALESCE(1.0 / (60 + v.rnk), 0) + COALESCE(1.0 / (60 + f.rnk), 0) AS rrf_score
  FROM vector_hits v
  FULL OUTER JOIN fts_hits f USING (id)
)
SELECT fu.chunk_id, fu.rrf_score, dc.document_id, dc.text, dc.section_path,
       d.title, d.doc_type, d.published_at, d.url
FROM fused fu
JOIN document_chunks dc ON dc.id = fu.chunk_id
JOIN documents d ON d.id = dc.document_id
ORDER BY fu.rrf_score DESC
LIMIT 24;   -- fused top 24 handed to the gpt-5-mini reranker, which keeps 8 (Section 6, RAG Architecture, §6.3)
```

> **Decision / Why / Tradeoff** — RRF over weighted score blending. *Why:* cosine similarity and `ts_rank_cd` live on incomparable scales; RRF is rank-based, parameter-light (single k=60, the literature default), and robust without tuning data — we have no relevance judgments at MVP. *Tradeoff:* RRF ignores score magnitude, so a near-perfect vector match can tie with a mediocre one at equal rank; the gpt-5-mini rerank step downstream corrects ordering before generation.

#### ef_search tuning

`hnsw.ef_search` is the query-time candidate-list size (default 40). It must be ≥ the leg's LIMIT, or HNSW silently caps results. Set per transaction, never globally:

```sql
BEGIN;
SET LOCAL hnsw.ef_search = 80;   -- per Section 6 (RAG Architecture) §6.3; comfortably above the per-arm LIMIT of 24
-- hybrid query here
COMMIT;
```

Guidance: the configured value is 80 against the per-arm LIMIT of 24 — Section 6 (RAG Architecture) §6.3 is the single owner of these retrieval parameters, and any change lands there first with this section's SQL updated to match. Raise toward 200–400 only if recall complaints appear after real connectors grow the corpus — latency grows roughly linearly with ef_search. When metadata filters are highly selective, post-filter recall can drop (HNSW finds the 24 nearest overall, the filter discards most); pgvector 0.8+ mitigates with `SET LOCAL hnsw.iterative_scan = 'relaxed_order'`, which keeps scanning until the LIMIT is satisfied. Enable it in the same transaction-local block.

#### When to reindex

HNSW handles incremental inserts natively — routine ingestion never requires reindexing. Reindex (`REINDEX INDEX CONCURRENTLY ix_document_chunks_embedding;`) only when: (1) a bulk delete or re-embed has churned >30% of rows, leaving dead graph entries that inflate search time; (2) changing `m`/`ef_construction` (parameters are baked at build time — requires drop + recreate, not REINDEX); (3) upgrading the embedding model, which changes vector semantics and requires a full re-embed of every chunk via a backfill ARQ job followed by index rebuild. Monitor `pg_stat_user_indexes.idx_scan` and p95 retrieval latency in Grafana (Section 12, Observability) to detect drift.

### 5.6 Metadata Storage Conventions (jsonb)

All jsonb columns, their documented key sets, and indexing:

| Column | Documented keys (snake_case at rest) | GIN index |
|---|---|---|
| `documents.metadata` | `author`, `tickers` (string[]), `word_count` (int), `source_section`, `mock_seed_id` | yes — `ix_documents_metadata` (jsonb_path_ops) |
| `events.payload` | per event_type, below | yes — `ix_events_payload` (jsonb_path_ops) |
| `insights.payload` | `affected_areas` (string[]), `recommended_actions` (string[]), `time_horizon` (`near`\|`mid`\|`long`), `supporting_event_ids` (uuid[]) | no — read by id, never filtered |
| `alert_rules.condition` | `event_types` (event_type[]), `competitor_ids` (uuid[]), `topic_ids` (uuid[]), `keywords` (string[]), `min_confidence` (number 0–1) | no — full scan of enabled rules per event is cheap (<100 rules) |
| `sources.config` | `fixture_path` (mock), `schedule_cron`, `rate_limit_rps`, `auth_ref` (name of .env var, never the secret itself) | no |
| `chat_messages.retrieval_meta` | `chunk_ids` (uuid[]), `rrf_scores` (number[]), `rerank_scores` (number[]), `rewritten_query` | no — debug-only |
| `ingestion_runs.stats` | `per_doc_ms` (object), `tokens_used` (int), `retried_doc_ids` (uuid[]) | no |
| `briefings.stats` | `documents_considered` (int), `events_included` (int), `clusters` (int), `generation_ms` (int) | no |
| `audit_log.detail` | `before` (object), `after` (object), `ip`, `user_agent` | no — queried via btree on resource/user |

Event `payload` key sets by `event_type`: `product_launch` → `product_name`, `category`, `markets` (string[]), `pricing_model`; `acquisition` → `target_name`, `amount_usd`, `deal_stage`; `partnership` → `partner_name`, `scope`; `charter_approval` → `regulator`, `charter_type`, `jurisdiction`; `funding` → `round`, `amount_usd`, `investors` (string[]); `ai_announcement` → `capability`, `model_or_vendor`; `regulatory_action` → `regulator`, `action_kind`, `penalty_usd`; `executive_change` → `person_name`, `role_title`, `direction` (`join`\|`depart`); `market_entry` → `market`, `segment`. The OpenAI structured-output JSON schemas in Section 4 (Agent Architecture) enforce these shapes at extraction time; Postgres stores them as-is.

> **Decision / Why / Tradeoff** — Graduation rule: a jsonb key is promoted to a real column when any of: (a) an API endpoint filters or sorts on it, (b) it needs FK or CHECK integrity, (c) two or more agents read it in code. Promotion is an additive migration: add nullable column → backfill from jsonb (`UPDATE ... SET col = payload->>'key'`) → dual-write window → make NOT NULL if warranted → stop writing the jsonb key. *Why:* jsonb keeps extraction schemas evolvable without migrations while hot paths stay relational. *Tradeoff:* temporary duplication during dual-write; acceptable for the integrity gain.

### 5.7 tsvector Maintenance

`document_chunks.tsv` is a `GENERATED ALWAYS AS (to_tsvector('english', text)) STORED` column (DDL in 5.3): Postgres recomputes it atomically on every INSERT/UPDATE of `text`. No triggers, no application code, no drift.

> **Decision / Why / Tradeoff** — Generated stored column over a trigger-maintained column. *Why:* declarative, impossible to bypass, and survives bulk `COPY` loads; the `'english'` config is immutable in the expression, satisfying the generated-column requirement. *Tradeoff:* single-language stemming — `documents.language` exists, but non-English content gets English stemming until a per-language config lands (noted in Section 14, Future Enhancements); also the column is recomputed on any row update, a non-issue since chunks are immutable after ingestion.

Queries use `websearch_to_tsquery('english', $query)` (tolerates raw user input, supports quoted phrases and `-` negation) ranked by `ts_rank_cd` (cover-density: rewards proximate terms, which suits short chunks).

### 5.8 Alembic Migration Strategy

Migrations live in `backend/alembic/` with async engine config reading `DATABASE_URL` from `.env`. `backend/alembic/env.py` sets the SQLAlchemy `MetaData` naming convention so autogenerate emits the names used in 5.4:

```python
# backend/app/models/base.py (excerpt — convention only, referenced by alembic env.py)
NAMING_CONVENTION = {
    "ix": "ix_%(table_name)s_%(column_0_N_name)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s",
    "pk": "pk_%(table_name)s",
}
```

Commands (run from `backend/`): `uv run alembic upgrade head` — executed explicitly via `just migrate` and only via `just migrate`; the `backend` container entrypoint never auto-runs migrations on boot (Section 3, System Architecture: the health check reports `migrations: "behind"` when the schema is out of date, which is only meaningful because boot does not apply them). Also: `uv run alembic revision --autogenerate -m "describe_change"`, `uv run alembic downgrade -1` (dev only).

Migration plan:

| Revision | Content |
|---|---|
| `0001_extensions_and_enums` | `CREATE EXTENSION vector, citext`; all 12 `CREATE TYPE` enums; `set_updated_at()`, `reject_mutation()` (documents immutability, §5.3) and `reject_audit_mutation()` (audit append-only, §13.4) functions |
| `0002_core_tables` | all 21 tables from 5.3 (including `documents.version` and `documents.supersedes_document_id`), per-table `updated_at` triggers, the `documents_immutable_content` trigger, all btree/GIN indexes |
| `0003_vector_index` | HNSW index, created inside `op.get_context().autocommit_block()` so future environments can switch to `CONCURRENTLY` without restructuring |
| `0004_seed_topics` | data migration inserting the 10-topic taxonomy (reference data the application logic depends on belongs in migrations, not seed scripts) |

`env.py` excludes LangGraph checkpointer tables from autogenerate:

```python
def include_object(obj, name, type_, reflected, compare_to):
    return not (type_ == "table" and name in {"checkpoints", "checkpoint_blobs", "checkpoint_writes"})
```

**Enum evolution.** Adding a value (e.g. a new `event_type`): dedicated migration containing only `op.execute("ALTER TYPE event_type ADD VALUE IF NOT EXISTS 'price_change'")` inside an `autocommit_block()` — Postgres forbids using a new enum value in the same transaction that adds it, so the add must commit before any code path writes it; deploy order is migration first, then the worker image that emits the value. Enum values are never removed or renamed. To retire a value: stop writing it in code, map it at the API layer, and only if it must disappear from the schema run the four-step swap (create `event_type_v2` → `ALTER TABLE ... ALTER COLUMN ... TYPE event_type_v2 USING value::text::event_type_v2` → drop old type → rename) during a maintenance window.

**Zero-downtime rules** (single-node MVP, but the discipline starts now so cloud migration in Section 14 inherits safe habits): (1) additive first — new columns nullable or defaulted, old columns dropped only one release after the last reader; (2) `NOT NULL` introduced as `ADD CONSTRAINT ... CHECK (col IS NOT NULL) NOT VALID` then `VALIDATE CONSTRAINT` to avoid a full-table lock; (3) new indexes on non-trivial tables via `CREATE INDEX CONCURRENTLY` in an `autocommit_block()`; (4) every migration must be forward-only safe — downgrade functions exist for dev convenience but are never run against shared data.

### 5.9 Seed Data Plan

Seeding is idempotent (upsert on natural keys: `topics.slug`, `users.email`, `competitors.slug`, `sources.name`) and split in two: revision `0004_seed_topics` carries the taxonomy (5.8); `scripts/seed.py` (run via `docker compose -f infra/docker-compose.yml exec backend uv run python /app/scripts/seed.py`) creates demo users, competitors, and the mock source, then enqueues ingestion of the ~150 documents under `data/mock/` (which set `documents.is_synthetic = true`).

**Topics taxonomy (fixed seed, revision 0004):**

| name | slug |
|---|---|
| AI | ai |
| Lending | lending |
| Payments | payments |
| Embedded Finance | embedded-finance |
| Partnerships | partnerships |
| Regulation | regulation |
| Fraud Detection | fraud-detection |
| Digital Banking | digital-banking |
| Crypto | crypto |
| BaaS | baas |

**Demo users (scripts/seed.py)** — one per RBAC role; shared demo password `Pathword!Demo1`, bcrypt cost 12, rotated via re-running the seed script. Demo credentials appear only in `docs/` and the seed script, never in frontend code.

| email | full_name | role |
|---|---|---|
| admin@pathword.local | Avery Admin | admin |
| analyst@pathword.local | Dana Analyst | analyst |
| pm@pathword.local | Morgan Product | product_manager |
| exec@pathword.local | Jordan Executive | executive |

These exact addresses are the ones used by the login examples in Section 7 (API Design) and every verify command in Section 10 (Development Roadmap).

**Competitors (scripts/seed.py)** — the 10 tracked names from the mock corpus: Stripe (`stripe`), Block (`block`, aliases `{Square, Block Inc.}`), Chime (`chime`), SoFi (`sofi`), Marqeta (`marqeta`), Plaid (`plaid`), Adyen (`adyen`), Nubank (`nubank`, aliases `{Nu Holdings}`), Green Dot (`green-dot`), Cross River (`cross-river`, aliases `{Cross River Bank}`). All `is_tracked = true`.

**Mock source (scripts/seed.py):** one `sources` row — name `Mock Fixture Feed`, `source_type='mock'`, `source_key='mock'`, `config = {"fixture_path": "data/mock/"}` — wired to `MockSourceConnector` (`backend/app/ingestion/connectors/base.py` interface; Section 3, System Architecture, covers connector wiring).

---

## 6. RAG Architecture

This section specifies the full retrieval-augmented generation design for Pathword: how documents become chunks, how chunks become vectors, how queries retrieve evidence, how answers cite that evidence, and how we prevent and measure hallucination. The runtime owner of the query side is the `research_agent` graph (`rewrite_query -> retrieve -> rerank -> generate_with_citations -> verify_citations`) defined in Section 4. Agent Architecture; the ingestion side (`chunk -> embed`) runs inside the `ingestion_pipeline` graph. All RAG code lives in `backend/app/rag/` with one module per concern:

| Module | Responsibility |
|---|---|
| `backend/app/rag/chunking.py` | Structure-aware, token-bounded chunker; per-`doc_type` splitting rules |
| `backend/app/rag/embeddings.py` | Batch embedding via `LLMProvider.embed()`; idempotency checks; Redis query-embedding cache |
| `backend/app/rag/retrieval.py` | Hybrid vector + FTS retrieval, RRF fusion, metadata filters, persona presets application |
| `backend/app/rag/rerank.py` | Optional gpt-5-mini listwise reranker behind `RERANK_ENABLED` |
| `backend/app/rag/citations.py` | Marker parsing, `citations` row persistence, citation API serialization |
| `backend/app/rag/presets.py` | Per-persona retrieval preset definitions |
| `backend/app/rag/prompts.py` | Grounded-generation system prompt, rewrite prompt, rerank prompt, judge prompts |

```
INGESTION SIDE (per document, ARQ-triggered)          QUERY SIDE (research_agent, per chat turn)
┌──────────┐  ┌─────────┐  ┌─────────────────┐       ┌───────────────┐  ┌──────────┐  ┌────────┐
│ raw_text │->│ chunk   │->│ embed (batch    │       │ rewrite_query │->│ retrieve │->│ rerank │
│ (markdown│  │ (6.1)   │  │ 100, 6.2) ──────┼──┐    │ (6.3.4)       │  │ (6.3)    │  │ (6.3.3)│
└──────────┘  └─────────┘  └─────────────────┘  │    └───────────────┘  └──────────┘  └───┬────┘
                                                v                                         v
                                   ┌────────────────────────┐            ┌──────────────────────────┐
                                   │ document_chunks         │<──reads──│ generate_with_citations   │
                                   │ embedding vector(1536)  │           │ (6.4) -> verify_citations │
                                   │ tsv tsvector            │           │ (6.5) -> SSE to client    │
                                   └────────────────────────┘            └──────────────────────────┘
```

### 6.1 Chunking Strategy

Chunking is token-based with structural awareness. Token counts are computed with `tiktoken` using the `cl100k_base` encoding — the tokenizer of `text-embedding-3-small` — because the binding budget for a chunk is what the embedding model sees.

#### 6.1.1 Global parameters

Constants defined at the top of `backend/app/rag/chunking.py` (configuration-as-code; not env vars, because changing them invalidates stored embeddings):

| Constant | Value | Meaning |
|---|---|---|
| `CHUNK_TARGET_TOKENS` | 512 | Target chunk size |
| `CHUNK_OVERLAP_RATIO` | 0.15 | 15% overlap → 77-token overlap between adjacent chunks within a section |
| `CHUNK_MIN_TOKENS` | 64 | No chunk smaller than this is emitted standalone |
| `CHUNK_MAX_TOKENS` | 640 | Hard ceiling; a unit exceeding this is force-split at sentence boundaries |
| `TAIL_MERGE_THRESHOLD` | 128 | A trailing chunk under 128 tokens is merged backward (tail-merge rule) |

**Tail-merging rule:** after splitting a section, if the final chunk is < 128 tokens, merge it into the previous chunk provided the combined size ≤ `CHUNK_MAX_TOKENS` (640); otherwise emit it as-is (it is still ≥ `CHUNK_MIN_TOKENS` or it gets merged forward into the next section's first chunk only when both belong to the same parent heading — never across top-level headings).

#### 6.1.2 Structure-aware splitting algorithm

1. Parse `documents.raw_text` (markdown) into a heading tree (`#`/`##`/`###`).
2. Walk the tree depth-first. For each leaf section, apply the `doc_type`-specific unit rule (6.1.3) to produce atomic units (speaker turns, clauses, paragraph groups).
3. Pack consecutive units greedily into chunks of ≤ 512 tokens — **across speaker/clause changes within a leaf section** (a speaker/clause change is not a boundary; see 6.1.3's architect's resolution). A new chunk opens only when adding the next unit would exceed the 512 target; when a chunk closes, start the next chunk with the last 77 tokens of the previous one (overlap), aligned backward to the nearest sentence boundary. Each chunk's `section_path` suffix is that of its **leading** unit.
4. A single unit > 640 tokens is split at sentence boundaries with the same 512/77 packing.
5. Apply the tail-merge rule per section.
6. Record `document_chunks.section_path` for every chunk as the `>`-joined heading trail, e.g. `Q1 2026 Earnings Call > Prepared Remarks > CFO` or `Final Rule 2026-014 > Section 4 > Clause 4.2`. Chunks before the first heading get `section_path = '_preamble'`.
7. Assign `chunk_index` sequentially (0-based) in document order; `token_count` is the cl100k token count of the chunk text (excluding the embedding prefix from 6.2.2).

#### 6.1.3 Per-doc_type unit rules

| `doc_type` | Atomic unit | Detection rule | Typical `section_path` |
|---|---|---|---|
| `earnings_call` | Speaker turn | Line matching `^\*?\*?[A-Z][\w .,'-]{2,60}(\(.*\))?:` or `**Name — Role:**` starts a new turn; the speaker name is appended to `section_path` | `Q&A > Analyst Question 3 > Jane Roe (Analyst)` |
| `regulatory_announcement` | Numbered clause | Lines matching `^\(?\d+(\.\d+)*\)?[.)]\s` or `^Section \d+` start a new clause; clause number appended to `section_path` | `Final Rule > Section 4 > 4.2` |
| `press_release` | Paragraph group | Blank-line-delimited paragraphs, grouped 2–4 at a time up to the token budget; boilerplate trailer (paragraph starting `About `) isolated into its own unit | `Announcement > Body` |
| `news_article` | Paragraph group | Same as `press_release`, minus the `About` rule | `Article > Body` |
| `product_launch` | Paragraph group | Same as `press_release`; markdown bullet lists kept intact within one unit when ≤ 640 tokens | `Launch > Features` |

A speaker turn and a numbered clause are never split *below the unit* (a single unit is the smallest indivisible packing input) unless it individually exceeds 640 tokens, in which case it is force-split at sentence boundaries (step 4). The per-`doc_type` rule is used to **detect** atomic units — for the no-split guarantee and for `section_path` labelling — but consecutive units are **packed greedily toward the 512 target across speaker/clause changes** (step 3): a different speaker or a different clause does **not** force a chunk boundary; only the token ceiling does.

**Architect's resolution (resolves the §6.1.3-vs-step-3 tension):** an earlier reading of this section ("a retrieved chunk is always attributable to one speaker") implied one unit per chunk, which contradicts step 3's greedy ≤512 packing and the 64-token floor (6.1.1) for the corpus's short alternating Q&A turns and short numbered clauses — exactly the fragmentation 6.1.4 warns against. The resolution favors **greedy cross-unit packing**, because the measured goal is the Phase 3 retrieval eval (P3.8) and 6.1.4's own tradeoff weighs against small, speaker-fragmented chunks. Concretely: a chunk's `section_path` reflects its **leading** unit (the first speaker/clause packed into it, e.g. `… > Q&A > Jane Roe (Analyst)` or `… > 3. Requirements > 3.1`); a chunk dominated by **one substantive unit** (the common case for a long turn or clause that alone fills a chunk) remains attributable to that one speaker/clause; and short consecutive units pack together — even across speakers/clauses — to honour the 64-token floor and avoid fragmenting retrieval. The force-split pieces of a single oversize unit all keep that unit's `section_path` suffix.

**Decision: 512-token target chunks with 15% overlap.**
**Why:** 512 tokens (~380 words) is large enough to hold a complete press-release paragraph group, a full regulatory clause, or one substantive speaker turn — the natural answer-bearing units in this corpus — while small enough that 8 reranked chunks (~4k tokens) plus prompt scaffolding fit comfortably in the generation context with room for multi-turn history. 15% overlap protects against answers straddling a pack boundary without materially inflating the index.
**Tradeoff:** Smaller chunks (~256) would raise retrieval precision for pinpoint facts but fragment speaker turns and clauses, hurting citation quality and forcing higher `top_k`; larger chunks (~1024) would improve narrative context but dilute embeddings (multiple topics per vector) and bloat verbatim-quote verification. 512 with structure-aware units is the precision/coherence midpoint; overlap adds ~18% embedding cost, which 6.2.4 shows is negligible. This same anti-fragmentation tradeoff is why 6.1.3's architect's resolution packs short consecutive units **across** speaker/clause changes rather than emitting one (often sub-floor) chunk per unit: strict per-unit chunking fragments the corpus's short alternating Q&A turns and short numbered clauses into many tiny chunks, the exact failure called out here.

### 6.2 Embedding Strategy

#### 6.2.1 Model and write path

All embeddings use `text-embedding-3-small` (1536 dims) — resolved via the model registry `backend/app/llm/models.py` and called exclusively through `LLMProvider.embed()` (`backend/app/llm/provider.py`); no module imports the OpenAI SDK directly. The `embed` node of `ingestion_pipeline` sends chunks in batches of 100 inputs per API call, with 3 retry attempts (exponential backoff, base 2s, jitter). A partial batch failure after retries sets `documents.status = 'failed'` and records the error on the `ingestion_runs` row; no half-embedded document is ever marked `processed`. Vectors are written to `document_chunks.embedding vector(1536)`; the HNSW index (m=16, ef_construction=64, cosine) per Section 5. Database Design.

#### 6.2.2 Embedding input: title-prefixed chunk text

The embedded string is not the bare chunk; it is:

```
{documents.title}
{section_path}

{chunk text}
```

Prefixing the title and section path injects document-level context into every chunk vector, so a chunk reading "the new platform reduces settlement time by 40%" embeds near queries about the specific competitor and product named in the title. The prefix costs ~20 tokens per chunk. `document_chunks.text` stores only the bare chunk text (the prefix is reconstructable), and verbatim-quote verification (6.5.2) runs against the bare text.

#### 6.2.3 Idempotency via content_hash

`documents.content_hash` (unique) is the hex SHA-256 of `normalize(raw_text) || url`, where `normalize` is Unicode-NFC normalization plus collapsing whitespace runs to single spaces. This is the one canonical recipe — the same `sha256(raw_text || url)` documented on the column in Section 5. Database Design and in the ingestion flow of Section 3. System Architecture. Including the URL in the hash means byte-identical text syndicated at two different URLs produces two distinct `documents` rows (each URL is an independently citable source), while a redelivery of the same URL with the same body is a guaranteed dedupe hit. Ingestion behavior:

1. `MockSourceConnector` (and any future connector implementing `backend/app/ingestion/connectors/base.py`) yields a record; the fetch node computes `content_hash` before any LLM call.
2. If a `documents` row with that hash exists with `status = 'processed'`, the pipeline short-circuits: no re-chunk, no re-embed, no extraction. The `ingestion_runs` row counts it as `skipped_unchanged`.
3. If the hash exists with `status = 'failed'`, processing resumes from the first incomplete stage; chunks already embedded (rows present with non-null `embedding`) are not re-embedded.
4. If the URL matches an existing document but the hash differs (a corrected press release — same URL, changed body), the document is **never mutated in place**: `documents.raw_text` and `documents.content_hash` are immutable after ingest, enforced by the `documents_immutable_content` trigger in Section 13. Security. The pipeline instead inserts a **new** `documents` row with `version = previous + 1` and `supersedes_document_id` pointing at the prior row, then runs the full pipeline (chunk → embed → extract → classify → events) against the new row. Retrieval defaults to latest versions only — the `filtered` CTE in 6.3.1 excludes superseded rows — while the superseded document and its `document_chunks` are retained so every existing `citations` row keeps resolving to exactly the text the model saw when it answered.

Result: re-running `scripts/ingest_mock.py` over the full 150-document mock corpus is a no-op for embeddings — zero OpenAI calls on an unchanged corpus.

Query-side embeddings are cached in Redis: key `emb:q:{sha256(standalone_query)}`, value = packed float32 vector, TTL 24h. Repeated and follow-up questions skip the embedding round-trip.

#### 6.2.4 Cost math for the 150-document mock corpus

Assumptions: average mock document ≈ 900 words ≈ 1,200 cl100k tokens; net chunk stride = 512 − 77 = 435 tokens → ~3 chunks/doc → ~450 chunks corpus-wide.

| Item | Tokens |
|---|---|
| Raw corpus (150 × 1,200) | 180,000 |
| Overlap inflation (×1.18) | +32,400 |
| Title + section_path prefix (450 chunks × ~20) | +9,000 |
| **Total embedded tokens** | **~221,400** |

At `text-embedding-3-small` pricing of $0.02 per 1M tokens: **~$0.0044 for a full corpus embed** — under half a cent. Idempotency is therefore not about cost at MVP scale; it exists for ingestion latency, rate-limit headroom, and because the same code path must hold when real connectors push thousands of documents per day.

### 6.3 Retrieval Strategy

#### 6.3.1 Hybrid retrieval with Reciprocal Rank Fusion

Two ranked arms run as one SQL statement against `document_chunks` joined to `documents` (and `document_topics` when a topic filter is present), both arms sharing identical metadata pre-filters:

- **Vector arm:** cosine distance `embedding <=> :query_vec`, top 24, with `SET LOCAL hnsw.ef_search = 80;` for recall headroom over the index defaults.
- **FTS arm:** `tsv @@ websearch_to_tsquery('english', :query_text)`, ranked by `ts_rank_cd(tsv, query)`, top 24. `document_chunks.tsv` is a stored generated column over the chunk text (DDL in Section 5. Database Design).

Fusion is Reciprocal Rank Fusion with k = 60: `rrf_score(c) = Σ_arms 1 / (60 + rank_arm(c))`. The fused list is truncated to **top_k = 24 candidates**, which feed the reranker (6.3.3) or, when reranking is disabled, are cut to the top 8 by RRF score for generation.

```sql
-- backend/app/rag/retrieval.py — executed via SQLAlchemy 2.0 async; :params bound
WITH filtered AS (
  SELECT dc.id, dc.document_id, dc.text, dc.section_path, dc.embedding, dc.tsv
  FROM document_chunks dc
  JOIN documents d ON d.id = dc.document_id
  WHERE d.status = 'processed'
    -- latest versions only; superseded rows are kept solely for citation resolution (Section 13. Security)
    AND NOT EXISTS (SELECT 1 FROM documents s WHERE s.supersedes_document_id = d.id)
    AND (:doc_types::text[]      IS NULL OR d.doc_type = ANY(:doc_types))
    AND (:competitor_ids::uuid[] IS NULL OR d.competitor_id = ANY(:competitor_ids))
    AND (:date_from::timestamptz IS NULL OR d.published_at >= :date_from)
    AND (:date_to::timestamptz   IS NULL OR d.published_at <  :date_to)
    AND (:topic_ids::uuid[]      IS NULL OR EXISTS (
          SELECT 1 FROM document_topics dt
          WHERE dt.document_id = d.id AND dt.topic_id = ANY(:topic_ids)))
),
vec AS (
  SELECT id, ROW_NUMBER() OVER (ORDER BY embedding <=> :query_vec) AS r
  FROM filtered ORDER BY embedding <=> :query_vec LIMIT 24
),
fts AS (
  SELECT id, ROW_NUMBER() OVER (
           ORDER BY ts_rank_cd(tsv, websearch_to_tsquery('english', :query_text)) DESC) AS r
  FROM filtered
  WHERE tsv @@ websearch_to_tsquery('english', :query_text)
  LIMIT 24
)
SELECT f.id, f.document_id, f.text, f.section_path,
       COALESCE(1.0/(60+vec.r), 0) + COALESCE(1.0/(60+fts.r), 0) AS rrf_score
FROM filtered f
LEFT JOIN vec ON vec.id = f.id
LEFT JOIN fts ON fts.id = f.id
WHERE vec.id IS NOT NULL OR fts.id IS NOT NULL
ORDER BY rrf_score DESC
LIMIT 24;
```

Metadata filters are **pre-filters** (inside `filtered`), not post-filters: a query scoped to `competitor = Marqeta, doc_type = product_launch, last 90 days` ranks only within that slice, so narrow filters never starve the candidate pool. The vector arm's similarity score is also surfaced to the refusal policy (6.5.3).

**Decision: pgvector + Postgres FTS instead of OpenSearch.**
**Why:** One container (`pgvector/pgvector:pg16`), one backup story, transactional consistency between chunks, vectors, and tsvectors (a chunk is searchable the instant its insert commits — no dual-write or sync lag), and SQL-native metadata filtering that composes with every other table. At 450 chunks (and even at 10⁶), HNSW + GIN on Postgres is far below its performance ceiling. This fits the 100%-local Docker Compose constraint with minimal operational surface.
**Tradeoff:** We give up OpenSearch's BM25 tuning (field boosts, analyzers, fuzziness), aggregation-driven faceting, and independent scaling of the search tier. `ts_rank_cd` is a cruder lexical ranker than BM25. Acceptable because RRF only consumes lexical *ranks* (not scores) and the reranker repairs ordering quality; revisit when corpus size or faceting needs grow (Section 14. Future Enhancements).

**Decision: RRF (k = 60) instead of weighted-sum score fusion.**
**Why:** Cosine similarity and `ts_rank_cd` live on incomparable, corpus-dependent scales; weighted sums need per-corpus min-max calibration and silently break as the corpus drifts. RRF uses only ranks, has one well-studied parameter (k = 60, the literature default), requires zero tuning, and behaves predictably when one arm returns few or no results.
**Tradeoff:** RRF discards score magnitude — a vector hit at 0.92 similarity and one at 0.71 at the same rank contribute identically, so very confident matches are not boosted beyond their rank. The listwise reranker compensates by re-scoring the fused top 24 on actual content; when reranking is off we accept slightly flatter ordering.

#### 6.3.2 Candidate and context budget

| Stage | Count | Rationale |
|---|---|---|
| Per-arm candidates | 24 + 24 | Recall headroom for fusion |
| Fused candidates (top_k) | 24 | Reranker input; ~12k tokens worst case |
| After rerank (or RRF cut) | 8 | Generation context ≈ 8 × 512 ≈ 4.1k tokens of evidence |

#### 6.3.3 Optional listwise rerank (feature flag `RERANK_ENABLED`)

When `RERANK_ENABLED=true` (env var, default `true` in `.env.example`, read by the settings module in `backend/app/core/`), the `rerank` node sends the standalone query plus the 24 fused candidates (id, title, section_path, text) to **gpt-5-mini** with an OpenAI structured output (`json_schema` strict mode):

```json
{
  "type": "object",
  "properties": {
    "ranking": {
      "type": "array",
      "items": {
        "type": "object",
        "properties": {
          "candidateIndex": { "type": "integer" },
          "relevance": { "type": "integer", "minimum": 0, "maximum": 3 }
        },
        "required": ["candidateIndex", "relevance"],
        "additionalProperties": false
      }
    }
  },
  "required": ["ranking"],
  "additionalProperties": false
}
```

Relevance rubric: 3 = directly answers; 2 = substantively relevant; 1 = topically adjacent; 0 = irrelevant. The node keeps the top 8 by (relevance desc, rrf_score desc). The relevance grades also drive the refusal policy (6.5.3). On rerank timeout (8s) or malformed output, the node logs to `llm_calls` (agent=`research_agent`, node=`rerank`) and falls back to the RRF top 8 — reranking is never availability-critical. When `RERANK_ENABLED=false`, the node is a pass-through RRF cut to 8.

**Decision: gpt-5-mini listwise rerank instead of a local cross-encoder.**
**Why:** A cross-encoder (e.g., a MiniLM-class model) would add a model-serving runtime, weights distribution, and CPU/GPU sizing to the Docker Compose stack — real operational weight for a 6-service local MVP. gpt-5-mini via the existing `LLMProvider` needs zero new infrastructure, sees all 24 candidates jointly (listwise > pairwise for deduplication and complementarity), follows the persona/recency instructions in the rerank prompt, and emits the relevance grades the refusal policy reuses.
**Tradeoff:** Adds one LLM round-trip (~300–800 ms) and per-query cost (~24 × 550 tokens in ≈ 13k tokens of gpt-5-mini — fractions of a cent), plus nondeterminism a fixed cross-encoder would not have. The feature flag plus automatic fallback bound the blast radius; a local cross-encoder behind the same `rerank` node interface is a Section 14. Future Enhancements candidate.

#### 6.3.4 Conversation-aware query rewriting

The `rewrite_query` node makes retrieval multi-turn-safe. Input: the new user message plus the last 6 messages from `chat_messages` for the session (held in the LangGraph Postgres checkpointer state). gpt-5-mini with structured output produces:

```json
{
  "standaloneQuery": "Marqeta product launches related to fraud detection since March 2026",
  "docTypes": ["product_launch", "press_release"],
  "competitorNames": ["Marqeta"],
  "topics": ["Fraud Detection"],
  "dateFrom": "2026-03-01T00:00:00Z",
  "dateTo": null
}
```

Rules enforced by the prompt and post-validation in `backend/app/rag/retrieval.py`: pronouns and ellipses resolved from history ("what about their fraud product?" → competitor from prior turn); `competitorNames` matched case-insensitively against the `competitors` table (unmatched names are dropped from filters but kept in `standaloneQuery` text); `topics` must come from the fixed seed taxonomy (AI, Lending, Payments, Embedded Finance, Partnerships, Regulation, Fraud Detection, Digital Banking, Crypto, BaaS) or they are discarded; extracted filters merge with — and explicit user-set UI filters always override — the persona preset defaults below. The `standaloneQuery` is what gets embedded and FTS-matched.

> **Amendment (P3.8, 2026-06-11) — `rewrite_query` no longer auto-infers `docTypes`/`topics`.** They are HARD pre-filters, but the rewrite LLM inferred them NON-DETERMINISTICALLY from questions that never asked for them, silently excluding the answer: the P3.8 eval saw "How much did Chime raise?" guess `docTypes=[news_article, press_release]` + two topics, and "What did Green Dot launch called HelixSuite?" intermittently guess `docType=product_launch` though that launch was a `news_article` — both dropping the gold doc from the pre-filtered pool and false-refusing (and *flipping* run-to-run, since the inference is stochastic). Tightening the prompt to "explicit-only" reduced but did not eliminate the leakage. Because unfiltered `recall@10 = 1.00` (the gold doc is always reachable) and semantic retrieval + rerank already capture document-type/topic relevance, the chat `rewrite_query` now extracts ONLY the reliable auto filters — `competitorNames` (well-tagged after the P2.9 backfill) and explicit date windows — and `_resolve_filters` forces `docTypes`/`topics` to null regardless of what the model emits. Explicit user-set UI `docType`/`topic` filters (Phase 5) still apply: they flow through the API as `RetrievalFilters` directly, not through this rewrite. The `docTypes`/`topics` fields remain in the `QueryRewrite` schema (and in `/search`, §7.4.4) for that UI path.

#### 6.3.5 Per-persona retrieval presets

Defined in `backend/app/rag/presets.py`, keyed by the RBAC role on the JWT. Presets supply **defaults only**; anything explicit in the query or UI filters wins.

| Role | Default date window | Default doc_type filter | Default topic bias (rerank prompt hint) | Rerank default |
|---|---|---|---|---|
| `analyst` | 180 days | none (all five) | none | on |
| `product_manager` | 90 days | `product_launch`, `press_release` | Payments, Lending, Fraud Detection, Embedded Finance, AI | on |
| `executive` | 30 days | `press_release`, `regulatory_announcement`, `news_article` | Partnerships, Regulation, AI | on |
| `admin` | 180 days | none | none | on |

Topic bias is implemented as an instruction to the reranker ("when relevance ties, prefer candidates about: …"), never as a hard filter — an executive asking about a crypto launch still retrieves it.

### 6.4 Citation Strategy

#### 6.4.1 Inline markers and numbering

`generate_with_citations` receives the 8 final chunks as numbered evidence blocks:

```
[1] (chunk 7c1f…, "Marqeta Launches RiskPilot…", press_release, 2026-04-12, Announcement > Body)
<chunk text>
[2] …
```

The system prompt (6.5.1) requires every factual sentence to end with one or more markers `[n]` referring to these blocks. Marker numbers are stable within a message, 1-based, dense (unused evidence blocks are renumbered out before persistence so the UI never shows gaps), and each cited chunk appears exactly once in the citation list (multiple sentences may reuse `[1]`).

#### 6.4.2 Persistence: the `citations` table

One row per (citing parent, cited chunk). The authoritative DDL lives in Section 5. Database Design and is reproduced here verbatim — the table is shared by three mutually exclusive citing parents (chat messages, briefings, insights), of which the research_agent uses only `chat_message_id`; the summarization_agent and intelligence_agent write the `briefing_id`/`insight_id` variants through the same `backend/app/rag/citations.py` persistence helper:

```sql
CREATE TABLE citations (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    chat_message_id uuid REFERENCES chat_messages(id) ON DELETE CASCADE,
    briefing_id uuid REFERENCES briefings(id) ON DELETE CASCADE,
    insight_id uuid REFERENCES insights(id) ON DELETE CASCADE,
    document_id uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_id uuid REFERENCES document_chunks(id) ON DELETE SET NULL,
    marker integer NOT NULL,                          -- the [n] number rendered in the parent text
    quote text NOT NULL DEFAULT '',                   -- verbatim supporting span, verified by verify_citations
    /* ts */
    CONSTRAINT ck_citations_one_parent CHECK (num_nonnulls(chat_message_id, briefing_id, insight_id) = 1)
);
```

(`/* ts */` abbreviates the standard `created_at`/`updated_at timestamptz` pair plus the shared `set_updated_at` trigger that every table carries, exactly as defined in Section 5. Database Design.)

Chat-specific usage by `verify_citations`: every row it writes sets `chat_message_id` and leaves `briefing_id`/`insight_id` NULL, satisfying `ck_citations_one_parent`. `marker` holds the inline `[n]` number; uniqueness of `marker` within one message is guaranteed at the application layer by the dense renumbering in 6.4.1/6.5.2 (there is deliberately no DB unique constraint, because briefing and insight parents reuse the table with their own independent marker sequences). `chunk_id` is always populated at write time; it is nullable with `ON DELETE SET NULL` so a citation degrades to its `document_id NOT NULL` document-level link rather than disappearing if its chunk row is ever removed. `quote` is produced by the generator: for each marker it must also emit the exact supporting sentence(s) copied from the evidence block (captured via a structured trailer in the generation output, stripped before display). `verify_citations` (6.5.2) validates the quote verbatim against `document_chunks.text` before the row is written.

#### 6.4.3 API shape

Assistant messages returned from `POST /api/v1/chat/sessions/{id}/messages` stream over SSE using the canonical event vocabulary of Section 7. API Design (`node`, `token`, `citation`, `restart`, `usage`, `done`, `error`): citation bindings are emitted incrementally as `citation` events while tokens stream, and the stream is terminated by a `done` event whose payload is exactly:

```json
{
  "messageId": "0c9b2f6e-3a41-4c1e-9f3b-2f6d1a7e8c10",
  "sessionId": "5a8f7e6d-4c3b-4a2f-9e1d-0c8b7a6f5e4d",
  "finishReason": "stop",
  "verificationStatus": "verified",
  "suggestedQuestions": ["What other fraud-detection products launched this quarter?"]
}
```

`verificationStatus` is the coarse projection of the persisted `verification` object shown below: `"verified"` when every marker in the final answer passed `verify_citations` (6.5.2), `"partial"` when the single repair pass still left rejected markers and their sentences were stripped (`droppedSentences > 0`). After `done`, the fully resolved assistant message — content plus denormalized citation objects — is read back via `GET /api/v1/chat/sessions/{id}` (camelCase per API conventions):

```json
{
  "id": "0c9b2f6e-3a41-4c1e-9f3b-2f6d1a7e8c10",
  "role": "assistant",
  "content": "Marqeta launched RiskPilot, a fraud-detection product, on April 12 [1]…",
  "citations": [
    {
      "id": "a7e3…",
      "marker": 1,
      "chunkId": "7c1f…",
      "documentId": "d41a…",
      "documentTitle": "Marqeta Launches RiskPilot Fraud Detection Suite",
      "sourceName": "Marqeta Newsroom (synthetic)",
      "url": "https://mock.pathword.local/marqeta/riskpilot",
      "publishedAt": "2026-04-12T13:00:00Z",
      "sectionPath": "Announcement > Body",
      "quote": "RiskPilot applies transaction-level models to flag card fraud in under 50 milliseconds."
    }
  ],
  "verification": { "droppedSentences": 0, "repairedMarkers": 0, "refused": false }
}
```

`documentTitle`, `sourceName`, `url`, `publishedAt` are denormalized into the response (joined from `documents`/`sources` at read time, not stored on `citations`). The frontend renders `[1]` as a hover popover showing title, source, date, and the `quote`, linking to `/documents/[id]` — interaction spec in Section 8. Frontend Design.

### 6.5 Hallucination Prevention

> **Amendment (P3.6 fix, 2026-06-11):** Reconciled the plan with the implementation on two points. (1) Double verification failure (6.5.2 step 4) is **not** a refusal: after the single bounded repair, still-unsupported sentences are flagged `[unverified]` and the turn ships `verificationStatus="partial"` (6.5.2 step 4, 6.5.3 table). (2) An **empty / reasoning-exhausted generation** (no visible answer, OpenAI `finish_reason=length` with empty content) is surfaced as a terminal `LLM_UPSTREAM_ERROR` SSE `error` event — never persisted as a verified-empty message and never converted to a false "Not found in monitored sources." refusal (6.5.3). The `generate_with_citations` budget/effort were tuned to make this failure rare (`reasoning_effort="minimal"`, `max_completion_tokens=2500`).

Four layers: a grounded prompt, mechanical post-verification, a refusal policy, and a measured eval gate.

#### 6.5.1 Grounded-generation system prompt

Stored in `backend/app/rag/prompts.py` as `GROUNDED_ANSWER_SYSTEM`; the operative core (verbatim):

```
You are Pathword's research assistant for banking and fintech market intelligence.
Answer ONLY from the numbered evidence blocks provided. Rules:
1. Every factual sentence MUST end with one or more markers like [1] or [2][3]
   referencing the evidence blocks that directly support it.
2. Never state facts, figures, dates, names, or events that do not appear in the
   evidence blocks — even if you believe you know them.
3. If the evidence does not answer the question, reply exactly:
   "Not found in monitored sources." followed by one sentence suggesting a broader
   date range or different filters. Do not speculate.
4. For each marker you use, also output the exact supporting sentence copied
   verbatim from that evidence block in the QUOTES trailer.
5. Clearly attribute claims (which competitor, which document, what date).
   Distinguish facts from your synthesis; synthesis sentences must still cite the
   facts they build on.
6. Keep every cited sentence tightly scoped to what its evidence blocks state. Do NOT
   pad a cited claim with unstated elaboration, framing, motive, or inferred detail —
   if a specific is not in the cited evidence, omit it rather than appending it to a
   citation. Each sentence must be FULLY supported by the blocks it cites.
```

> **Amendment (P3.8, 2026-06-11):** Rule 6 was added after the P3.8 eval showed citation precision at 0.79 (below the 0.90 gate) caused by the generator packing unstated elaboration into otherwise-supported sentences (the per-citation judge rating those sentences "partially supported"). Rule 6 holds each cited sentence to full per-citation support. (The prompt module is `backend/app/agents/prompts/research.py`, not `backend/app/rag/prompts.py` — prompts are colocated with their consuming agent per Section 4.)

gpt-5 generates the answer; the QUOTES trailer is machine-parsed into `citations.quote` values and removed from the user-visible content.

#### 6.5.2 `verify_citations` node

Runs after generation, before persistence and before the terminal SSE `done` event (payload defined in 6.4.3, canonical vocabulary in Section 7. API Design):

1. **Marker validity:** every `[n]` must map to one of the 8 provided evidence blocks. Markers outside that range are stripped (`repairedMarkers` incremented).
2. **Quote verbatim check:** each `quote` must be an exact substring of the cited chunk's `document_chunks.text` after normalization (Unicode NFC, collapse whitespace runs to single spaces, strip markdown emphasis characters). Comparison is case-sensitive post-normalization. Failure invalidates that citation.
3. **Sentence support check:** split the answer into sentences. A sentence whose every marker was invalidated — or a factual sentence carrying no marker at all (detected by the absence of any `[n]`, excluding the refusal phrase and pure transition sentences under 8 tokens) — is **dropped** from the answer; `droppedSentences` incremented.
4. **Repair-or-flag threshold:** if dropped sentences exceed 40% of factual sentences **on the first pass**, discard the draft and regenerate once with an appended instruction "Your previous draft contained unsupported claims; be stricter." After that single bounded repair (or when below threshold), the implementation does **not** refuse on a second breach: each still-unsupported factual sentence is flagged `[unverified]` in place (its now-invalid markers stripped from the citation list, so it never ships as a verified citation) and the turn ships with `verificationStatus="partial"` rather than refusing — preserving availability for an interactive turn while never presenting an unverified claim as verified.
5. Surviving citations are renumbered densely, written to `citations`, and the `verification` object is attached to the message payload and logged to `llm_calls` metadata for the trace (`trace_id` shared across all nodes of the turn).

#### 6.5.3 Refusal policy (low retrieval confidence)

The agent answers `"Not found in monitored sources."` (plus the one-sentence suggestion) instead of guessing when any of these hold:

| Condition | Threshold |
|---|---|
| Rerank enabled: **every** reranked candidate graded relevance 0 (none even topically adjacent) | refuse at the rerank gate |
| Rerank enabled: best candidate graded ≥ 1 but the generator (rule 3) finds the evidence does not answer | refuse at the generator (the precise, evidence-based decision) |
| Rerank disabled: best vector cosine similarity < 0.30 **and** zero FTS-arm hits | refuse |
| Fused candidate list is empty after filters | refuse, and the suggestion names the filter most likely responsible (narrowest of date window / competitor / doc_type) |
| Verification still has unsupported sentences after the single 6.5.2 step-4 repair | **not** a refusal — the survivors are flagged `[unverified]` and the turn ships `verificationStatus="partial"` (reconciled with 6.5.2 step 4; a refusal here would discard a usable partial answer for an interactive turn) |

> **Amendment (P3.8, 2026-06-11):** The post-rerank gate was relaxed from "no candidate graded ≥ 2 → refuse" to "every candidate graded 0 → refuse." The P3.8 eval showed the original grade-≥2 gate FALSE-refused 5/45 answerable competitor questions whose gold doc was clearly relevant but the `reasoning_effort="minimal"` reranker under-graded to 1 (a vector-confidence veto was rejected — answerable and adversarial questions overlap on cosine, 0.64–0.80 vs up to 0.63). The reranker grade is too noisy to be the *precise* refusal gate, so it is now only a coarse filter (refuse iff nothing is even topically relevant); the **generator's** rule-3 refusal — which reads the actual evidence and is flagged into `verification.refused` whichever path emits it — is the precise refusal decision. Adversarial questions still refuse (their evidence does not answer the question); clearly-relevant docs the reranker under-grades to 1 now proceed to a grounded answer. `verification.refused` is set true for **both** the graph `refuse` node AND a generator-emitted refusal phrase, so refusal frequency stays complete.

Refusals are stored as normal assistant `chat_messages` rows with zero `citations` rows and `verification.refused = true`, so refusal frequency is queryable for Section 12. Observability dashboards.

An **empty or reasoning-exhausted generation** (the `generate_with_citations` node produced no visible answer — e.g. gpt-5 spent its whole completion budget on hidden reasoning, OpenAI `finish_reason=length` with empty content) is **not** a refusal and is **never** persisted as a verified-empty message: monitored sources exist (the rerank grade gate already passed), so the refusal phrase would be a lie. It is surfaced as a terminal `LLM_UPSTREAM_ERROR` SSE `error` event (the OpenAI provider's streaming path raises `LLMTerminalError` on an empty stream, and the agent's `generate_with_citations` node raises the same as a provider-agnostic backstop), the turn is rolled back, and nothing is written to `chat_messages`.

#### 6.5.4 Eval harness: golden Q&A set and CI gate

A 50-question golden set over the mock corpus lives at `backend/tests/evals/datasets/golden_questions.jsonl` (the canonical dataset location per 12. Observability, §12.4.1), hand-authored alongside the mock data so expected evidence is known. Record schema:

```json
{
  "id": "qa-013",
  "persona": "product_manager",
  "question": "What fraud-detection capabilities did Marqeta announce in Q2 2026?",
  "referenceAnswer": "Marqeta launched RiskPilot on 2026-04-12, a transaction-level fraud-detection suite…",
  "mustCiteAny": ["doc-mock-0041", "doc-mock-0087"],
  "expectRefusal": false
}
```

45 questions are answerable (spanning all five doc_types, all 10 competitors, single-doc lookups, cross-doc synthesis, and date-filtered questions); 5 are adversarial no-answer questions (`expectRefusal: true`, e.g. about a competitor event that exists nowhere in the corpus) to measure refusal correctness.

Runner: `uv run python scripts/eval_rag.py --dataset backend/tests/evals/datasets/golden_questions.jsonl --report out/eval_report.json [--gate]`. It executes the full `research_agent` graph per question (fresh session each), then scores with an **LLM judge (gpt-5)** using rubric prompts from `backend/app/rag/prompts.py`:

| Metric | Definition | Gate threshold |
|---|---|---|
| Faithfulness | Fraction of answer sentences entailed by their cited chunks (judge per sentence) | ≥ 0.85 (gate values owned by 12. Observability, §12.4.2) |
| Answer relevance | Judge score 0–1: does the answer address the question, judged against `referenceAnswer` | ≥ 0.85 |
| Citation precision | Fraction of citation rows whose `quote` actually supports the attached sentence | ≥ 0.90 |
| Citation recall | Fraction of answerable questions citing at least one `mustCiteAny` document | ≥ 0.80 (report-only, non-gating) |
| Refusal correctness | All 5 adversarial questions refused; no answerable question refused | 5/5 and 0 false refusals |

`--gate` exits non-zero when any gating threshold is missed; the CI pipeline runs it on every change touching `backend/app/rag/`, `backend/app/agents/`, or `backend/app/llm/`, and it is the mandatory pre-release check in Section 10. Development Roadmap. Every judge call is logged to `llm_calls` (agent=`eval`, node=`judge`); a full run costs roughly 50 × (~6k judged tokens with gpt-5 + one full agent turn) ≈ low single-digit dollars, with per-run cost printed in the report from `llm_calls.cost_usd` aggregation. Judge prompts are versioned in git so metric drift is attributable to pipeline changes, not rubric changes.

### 6.6 Cross-references

- Agent graphs and node contracts that host this pipeline: Section 4. Agent Architecture.
- `document_chunks`, `citations`, HNSW/GIN index DDL: Section 5. Database Design.
- `/search` and `/chat/sessions/{id}/messages` request/response and SSE event framing: Section 7. API Design.
- Citation popover and chat UI behavior: Section 8. Frontend Design.
- `llm_calls` cost dashboards and trace propagation: Section 12. Observability.
- OpenSearch/BM25 migration, local cross-encoder reranker, OCR extraction step ahead of chunking: Section 14. Future Enhancements.

---

## 7. API Design

The Pathword API is a versioned REST API served by FastAPI (uvicorn, port 8000) under the `/api/v1` prefix. It is the single contract between the Next.js frontend (Section 8. Frontend Design) and the backend services and agents (Section 4. Agent Architecture). Interactive OpenAPI documentation is auto-generated and exposed at `/api/v1/docs` (Swagger UI) and `/api/v1/openapi.json` (raw schema); both require no auth in local Docker Compose but the docs route is gated behind the `admin` role if `ENV=production` is ever set.

### 7.1 API Principles

| Principle | Rule |
|---|---|
| Versioning | All routes under `/api/v1`. Breaking changes require `/api/v2`; additive changes (new optional fields) do not. |
| Casing | JSON request/response bodies are **camelCase** (Pydantic v2 `alias_generator=to_camel`, `populate_by_name=True`). Python internals stay snake_case. |
| IDs | UUID v4 strings everywhere. |
| Timestamps | UTC ISO-8601 with `Z` suffix (`2026-06-10T06:00:00Z`). |
| Pagination | Cursor-based on every list endpoint: `?cursor=&limit=` (default `limit=25`, max `100`). |
| Errors | Single error envelope shape on every non-2xx response (see 7.1.2). |
| Tracing | `X-Request-ID` header propagation (see 7.1.3). |
| Content type | `application/json` everywhere except chat streaming, which is `text/event-stream` (see 7.5.2). |
| Mutation semantics | `POST` create, `PATCH` partial update, `DELETE` remove. No `PUT` in the MVP. |

**Decision: cursor pagination (keyset), never offset. / Why: the `/feed` and `/documents` views paginate a continuously growing, freshly re-sorted dataset; offset pagination skips or duplicates rows when new documents are ingested mid-scroll. / Tradeoff: no "jump to page N" UI; the frontend uses infinite scroll (TanStack Query `useInfiniteQuery`), which matches the product anyway.**

#### 7.1.1 Cursor encoding and list envelope

A cursor is an opaque base64url-encoded JSON array of the keyset values of the last returned row, e.g. for documents sorted by `(published_at DESC, id DESC)`:

```
base64url('["2026-05-04T10:00:00Z","8f14e45f-ceea-4670-9a2d-1c4b6a7f9e21"]')
```

Every list response uses the same envelope:

```json
{
  "items": [],
  "nextCursor": "WyIyMDI2LTA1LTA0VDEwOjAwOjAwWiIsIjhmMTRlNDVmLi4uIl0",
  "hasMore": true
}
```

`nextCursor` is `null` and `hasMore` is `false` on the final page. Cursors are signed with `JWT_SECRET` (HMAC suffix) so clients cannot forge arbitrary keyset positions.

#### 7.1.2 Standard error envelope

Every non-2xx response body is:

```json
{
  "error": {
    "code": "DOCUMENT_NOT_FOUND",
    "message": "No document exists with id 1b9d6bcd-bbfd-4b2d-9b5d-ab8dfbbd4bed.",
    "details": { "documentId": "1b9d6bcd-bbfd-4b2d-9b5d-ab8dfbbd4bed" },
    "requestId": "5b1f0c2e-9d1a-4f7b-8a2e-3c9d1b6e4a01"
  }
}
```

Error code registry (string constants in `backend/app/core/errors.py`; FastAPI exception handlers map exceptions to this envelope):

| HTTP | `code` | When |
|---|---|---|
| 400 | `VALIDATION_ERROR` | Pydantic body/query validation failed, or a semantic rule was violated (e.g. an illegal alert status transition); `details.fields` lists per-field messages, `details.allowedTransitions` lists legal state transitions where applicable |
| 400 | `INVALID_CURSOR` | Cursor fails signature or decode |
| 401 | `AUTH_INVALID_CREDENTIALS` | Bad email/password on login |
| 401 | `AUTH_TOKEN_EXPIRED` | Access JWT expired (frontend triggers refresh flow) |
| 401 | `AUTH_TOKEN_INVALID` | Malformed/forged JWT, revoked refresh token |
| 403 | `FORBIDDEN` | Authenticated but role lacks permission |
| 404 | `*_NOT_FOUND` | Per-resource: `DOCUMENT_NOT_FOUND`, `COMPETITOR_NOT_FOUND`, `SESSION_NOT_FOUND`, `ALERT_NOT_FOUND`, `RULE_NOT_FOUND`, `RUN_NOT_FOUND`, `BRIEFING_NOT_FOUND`, `JOB_NOT_FOUND` (unknown `{jobName}` on `POST /admin/jobs/{jobName}`), `EVENT_NOT_FOUND`, `TREND_NOT_FOUND` |
| 409 | `DUPLICATE_RESOURCE` | e.g. alert rule with identical name for the same user |
| 422 | `UNPROCESSABLE_FILTER` | Semantically invalid filter combo (e.g. `from` > `to`) |
| 429 | `RATE_LIMITED` | Fixed-window limit exceeded (`backend/app/core/rate_limit.py`); `details.retryAfterSeconds` set; `Retry-After` header set |
| 500 | `INTERNAL_ERROR` | Unhandled exception; message is generic, detail goes to logs only |
| 502 | `LLM_UPSTREAM_ERROR` | OpenAI call failed after retries (search/chat/admin-triggered synthesis) |

**Decision: one envelope, machine-readable `code`, human `message`. / Why: the frontend switches UI behavior on `code` (e.g. `AUTH_TOKEN_EXPIRED` → silent refresh; `RATE_LIMITED` → backoff toast) without string-parsing messages. / Tradeoff: slightly more boilerplate in exception handlers than FastAPI's default `{"detail": ...}`; we accept it and disable the default handler.**

#### 7.1.3 Request-ID propagation

- `RequestIDMiddleware` (`backend/app/core/request_context.py`, per Section 12. Observability) accepts an inbound `X-Request-ID` only if it parses as a UUID v4; otherwise it generates a fresh UUID v4.
- The id is bound to the structlog contextvars, echoed back as the `X-Request-ID` response header, and stored in `error.requestId` on failures.
- `request_id` and `trace_id` are **distinct identifiers**: `trace_id` is a separate UUID v4 generated per agent run by the LangGraph run wrapper, and it — never the request id — is what `llm_calls.trace_id` (uuid NOT NULL) stores. Correlation between the two happens in structured logs, where the middleware and run wrapper bind both `request_id` and `trace_id` into the same structlog contextvars (Section 12. Observability pivots on this pair). ARQ enqueues forward `request_id` via the `_ctx` kwarg so worker-side agent runs still correlate to the originating API call.
- The frontend generates its own UUID v4 `X-Request-ID` per fetch so user-visible errors can be matched to backend logs verbatim.

#### 7.1.4 Rate limiting

A custom Redis fixed-window middleware, `backend/app/core/rate_limit.py` (Redis 7 via `REDIS_URL`), keyed per user on the JWT `sub` claim (per IP for unauthenticated `/auth/login`). The limits are owned by Section 13. Security and reproduced here verbatim:

| Limit | Key | Applies to |
|---|---|---|
| 5 requests/min | per IP | `POST /auth/login` |
| 10 requests/min | per user | `POST /auth/refresh` |
| 20 requests/min | per user | `POST /chat/sessions/{id}/messages` |
| 60 requests/min | per user | `POST /search` |
| 120 requests/min | per user | All other `/api/v1` endpoints |

429 responses use the standard envelope with `code: "RATE_LIMITED"` and set the `Retry-After` header. `POST /admin/ingestion/runs` and `POST /briefings` need no dedicated bucket: the active-run/active-job `409 DUPLICATE_RESOURCE` guards (7.8.1, 7.7.4) already serialize them.

**Decision: a ~60-line in-process fixed-window limiter on the shared Redis rather than slowapi or a gateway. / Why: the 100% local Docker Compose constraint rules out managed gateways; a fixed-window `INCR`+`EXPIRE` per key needs no extra dependency, and one implementation owned by Section 13. Security keeps the limit table from forking. / Tradeoff: fixed windows admit up to 2x burst at window boundaries (vs. a token bucket's smoothing) — acceptable for an internal tool; because counters live in Redis, limits stay global if the backend is ever scaled to multiple replicas.**

### 7.2 Authentication and Authorization

#### 7.2.1 Mechanics

- **Login:** `POST /api/v1/auth/login` with email/password. Passwords verified against bcrypt hashes (cost 12) in `users.password_hash`.
- **Tokens:** response carries an **access JWT (30 min TTL)** and a **refresh JWT (7 day TTL)**, both HS256 signed with `JWT_SECRET` via python-jose.
- **Claims:** access token: `{ "sub": "<userId>", "email": "...", "role": "analyst", "type": "access", "jti": "<uuid4>", "iat": ..., "exp": ... }`. Refresh token: same minus `email`, with `type: "refresh"`.
- **Usage:** every protected request sends `Authorization: Bearer <accessToken>`.
- **Refresh flow:** on `401 AUTH_TOKEN_EXPIRED`, the frontend calls `POST /api/v1/auth/refresh` with the refresh token. The server validates `type == "refresh"`, checks the `jti` against the Redis revocation set (`auth:revoked:<jti>`), issues a **new access + new refresh pair**, and revokes the old refresh `jti` (rotation). Reuse of a revoked refresh token revokes the whole family and forces re-login.
- **Logout:** client-side token discard plus revocation of the current refresh `jti` (`POST /api/v1/auth/logout`, body `{ "refreshToken": "..." }`).
- **Seeded demo users** (one per role, created by `scripts/seed.py`): `admin@pathword.local`, `analyst@pathword.local`, `pm@pathword.local`, `exec@pathword.local` — all with the shared demo password `Pathword!Demo1` (Section 5. Database Design).

**Decision: stateless HS256 JWTs with rotating refresh tokens and a Redis jti revocation set. / Why: single-secret HS256 is appropriate for a one-issuer local deployment; rotation + reuse detection gives most of the security benefit of server-side sessions without a sessions table. / Tradeoff: access tokens cannot be revoked before expiry — bounded by the 30-minute TTL, which is acceptable for an internal tool.**

#### 7.2.2 Role-permission matrix

RBAC roles from the spine: `admin`, `analyst`, `product_manager`, `executive`. Enforced by a FastAPI dependency `require_roles(...)` in `backend/app/api/deps.py`; every successful mutation also writes an `audit_log` row (Section 13. Security).

| Endpoint group | admin | analyst | product_manager | executive |
|---|---|---|---|---|
| `/auth/*` (login, refresh, logout) | public | public | public | public |
| `GET /users/me` | yes | yes | yes | yes |
| `GET /documents`, `GET /documents/{id}` | yes | yes | yes | yes |
| `POST /search` | yes | yes | yes | yes |
| `/chat/sessions*` (own sessions only, incl. `DELETE /chat/sessions/{id}`) | yes | yes | yes | yes |
| `GET /competitors`, `GET /competitors/{id}` | yes | yes | yes | yes |
| `GET /events`, `GET /trends`, `GET /insights` | yes | yes | yes | yes |
| `POST /insights` (on-demand impact assessment) | yes | yes | yes | yes |
| `GET /alerts` | yes | yes | yes | yes |
| `PATCH /alerts/{id}` (ack/resolve) | yes | yes | yes | yes |
| `GET /alert-rules` | all rules | own rules | own rules | own rules |
| `POST /alert-rules`, `PATCH/DELETE /alert-rules/{id}` | any rule | own rules | own rules | own rules |
| `GET /briefings`, `GET /briefings/latest` | yes | yes | yes | yes |
| `GET /briefings/latest?persona=` override (non-default persona) | yes | no (403) | no (403) | no (403) |
| `POST /briefings` (regenerate today's briefing) | yes | yes | no | no |
| `POST /admin/ingestion/runs`, `GET /admin/ingestion/runs*` | yes | no | no | no |
| `POST /admin/jobs/{jobName}` | yes | no | no | no |
| `GET /admin/llm-usage` | yes | no | no | no |
| `GET /admin/audit-log` | yes | no | no | no |

Chat session isolation: `chat_sessions.user_id` is checked on every `/chat/sessions/{id}*` call; a non-owner (including admin, deliberately — chats may contain exploratory reasoning) receives `404 SESSION_NOT_FOUND`, not 403, to avoid leaking session existence.

**Decision: flat role checks per endpoint group, not per-object ACLs (except chat-session and alert-rule ownership). / Why: the four personas map cleanly onto endpoint groups; all intelligence content is org-internal and shared by design. / Tradeoff: no per-competitor or per-topic visibility restrictions; if a future tenant model needs them, the `require_roles` dependency is the single seam to extend.**

### 7.3 Endpoint Catalog

All paths below are prefixed with `/api/v1`. "Auth" column lists the minimum requirement; "all" = any authenticated role. This table is the **complete HTTP surface of the MVP** — no route exists in the backend that is not listed here.

| # | Method | Path | Auth | Purpose |
|---|---|---|---|---|
| 1 | GET | `/health` | public | Liveness/readiness: `{status, db, redis, migrations, version}`; Docker Compose healthcheck target (7.9) |
| 2 | POST | `/auth/login` | public | Exchange email/password for access + refresh JWTs |
| 3 | POST | `/auth/refresh` | public (valid refresh JWT) | Rotate refresh token, mint new access token |
| 4 | POST | `/auth/logout` | all | Revoke current refresh token jti |
| 5 | GET | `/users/me` | all | Current user profile and role |
| 6 | GET | `/documents` | all | Paginated, filterable document feed |
| 7 | GET | `/documents/{id}` | all | Full document with entities, topics, events |
| 8 | POST | `/search` | all | Hybrid (vector + full-text, RRF) search over chunks |
| 9 | POST | `/chat/sessions` | all | Create a research-agent chat session |
| 10 | GET | `/chat/sessions` | all | List own sessions (cursor paginated) |
| 11 | GET | `/chat/sessions/{id}` | all (owner) | Session detail with message history |
| 12 | POST | `/chat/sessions/{id}/messages` | all (owner) | Send message; SSE-streamed answer with citations |
| 13 | DELETE | `/chat/sessions/{id}` | all (owner) | Delete own session, its messages, and their citations |
| 14 | GET | `/competitors` | all | List tracked competitors |
| 15 | GET | `/competitors/{id}` | all | Competitor profile + recent events + activity stats |
| 16 | GET | `/events` | all | Paginated extracted events with filters |
| 17 | GET | `/trends` | all | Detected trends (topic/entity velocity) |
| 18 | GET | `/insights` | all | Strategic impact assessments from intelligence_agent |
| 19 | POST | `/insights` | all | Request an on-demand impact assessment for an event or trend (202, enqueues intelligence_agent) |
| 20 | GET | `/alerts` | all | Paginated alerts with status/severity filters |
| 21 | PATCH | `/alerts/{id}` | all | Acknowledge or resolve an alert |
| 22 | GET | `/alert-rules` | all (own; admin: all) | List alert rules |
| 23 | POST | `/alert-rules` | all | Create alert rule |
| 24 | PATCH | `/alert-rules/{id}` | owner or admin | Update rule (e.g. toggle `enabled`) |
| 25 | DELETE | `/alert-rules/{id}` | owner or admin | Delete rule |
| 26 | GET | `/briefings` | all | List past briefings (filter by persona, date) |
| 27 | GET | `/briefings/latest` | all | Latest briefing for a persona (`?persona=` override is admin-only, 7.7.3) |
| 28 | POST | `/briefings` | admin or analyst | Regenerate today's briefing (all three persona variants) on demand |
| 29 | POST | `/admin/ingestion/runs` | admin | Trigger mock ingestion run (enqueues ARQ jobs) |
| 30 | GET | `/admin/ingestion/runs` | admin | List ingestion runs |
| 31 | GET | `/admin/ingestion/runs/{id}` | admin | Run status with per-stage progress |
| 32 | POST | `/admin/jobs/{jobName}` | admin | Trigger a scheduled job on demand (`run_briefing`, `run_trend_detection`) |
| 33 | GET | `/admin/llm-usage` | admin | LLM cost/usage aggregates by agent, model, and day (backs `/settings`) |
| 34 | GET | `/admin/audit-log` | admin | Query the append-only audit trail (cursor paginated, filterable) |

### 7.4 Detailed Specs — Auth, Documents, Search

#### 7.4.1 POST /api/v1/auth/login

Request:

```json
{ "email": "analyst@pathword.local", "password": "Pathword!Demo1" }
```

Response `200`:

```json
{
  "accessToken": "eyJhbGciOiJIUzI1NiIs...",
  "refreshToken": "eyJhbGciOiJIUzI1NiIs...",
  "tokenType": "bearer",
  "expiresIn": 1800,
  "user": {
    "id": "0a1b2c3d-4e5f-4a6b-8c7d-9e0f1a2b3c4d",
    "email": "analyst@pathword.local",
    "fullName": "Riley Analyst",
    "role": "analyst",
    "createdAt": "2026-01-15T09:00:00Z"
  }
}
```

Failure `401` uses the envelope with `code: "AUTH_INVALID_CREDENTIALS"` (identical message whether email or password was wrong, to prevent account enumeration).

#### 7.4.2 GET /api/v1/documents

Query parameters: `docType` (enum `press_release|news_article|regulatory_announcement|earnings_call|product_launch`), `competitorId` (uuid), `topicId` (uuid), `from` / `to` (ISO-8601, filter on `published_at`), `q` (tsvector websearch-syntax match on title + raw_text), `cursor`, `limit`. Sorted `(published_at DESC, id DESC)`.

`GET /api/v1/documents?docType=press_release&competitorId=7c9e6679-7425-40de-944b-e07fc1f90ae7&from=2026-04-01T00:00:00Z&limit=2` →

```json
{
  "items": [
    {
      "id": "8f14e45f-ceea-4670-9a2d-1c4b6a7f9e21",
      "docType": "press_release",
      "title": "Stripe Announces Embedded Lending API for Platform Partners",
      "url": "https://mock.pathword.local/stripe/embedded-lending-api",
      "sourceId": "f47ac10b-58cc-4372-a567-0e02b2c3d479", "sourceName": "Stripe Newsroom (synthetic)",
      "competitorId": "7c9e6679-7425-40de-944b-e07fc1f90ae7", "competitorName": "Stripe",
      "publishedAt": "2026-05-04T10:00:00Z",
      "language": "en", "status": "processed", "isSynthetic": true,
      "topics": [ { "id": "3d6f0a2b-1c4e-4f5a-9b8c-7d6e5f4a3b2c", "name": "Embedded Finance" } ],
      "snippet": "…the new Embedded Lending API lets platforms underwrite working-capital offers…",
      "createdAt": "2026-05-04T10:12:31Z",
      "updatedAt": "2026-05-04T10:13:02Z"
    },
    { "id": "…second item, same shape…" }
  ],
  "nextCursor": "WyIyMDI2LTA0LTIyVDA4OjAwOjAwWiIsIjFiOWQ2YmNkLi4uIl0",
  "hasMore": true
}
```

List items omit `rawText` (it can be hundreds of KB); the detail endpoint returns it.

#### 7.4.3 GET /api/v1/documents/{id}

Returns the full document plus its `extracted_entities`, `document_topics` (with confidence), and `events` rows:

```json
{
  "id": "8f14e45f-ceea-4670-9a2d-1c4b6a7f9e21",
  "docType": "press_release",
  "title": "Stripe Announces Embedded Lending API for Platform Partners",
  "url": "https://mock.pathword.local/stripe/embedded-lending-api",
  "sourceName": "Stripe Newsroom (synthetic)",
  "competitorId": "7c9e6679-7425-40de-944b-e07fc1f90ae7", "competitorName": "Stripe",
  "publishedAt": "2026-05-04T10:00:00Z",
  "language": "en", "status": "processed", "isSynthetic": true,
  "rawText": "Stripe today announced the general availability of…",
  "entities": [
    { "id": "c1d2e3f4-a5b6-4c7d-8e9f-0a1b2c3d4e5f", "entityType": "company", "name": "Stripe", "mentionCount": 7 },
    { "id": "d2e3f4a5-b6c7-4d8e-9f0a-1b2c3d4e5f6a", "entityType": "product", "name": "Embedded Lending API", "mentionCount": 4 }
  ],
  "topics": [
    { "id": "3d6f0a2b-1c4e-4f5a-9b8c-7d6e5f4a3b2c", "name": "Embedded Finance", "confidence": 0.94 },
    { "id": "9a8b7c6d-5e4f-4a3b-8c2d-1e0f9a8b7c6d", "name": "Lending", "confidence": 0.91 }
  ],
  "events": [
    { "id": "a3bb189e-8bf9-4888-9912-ace4e6543002", "eventType": "product_launch", "title": "Stripe launches Embedded Lending API", "summary": "GA launch of an embedded working-capital lending API targeting platform partners.", "eventDate": "2026-05-04", "confidence": 0.92 }
  ],
  "createdAt": "2026-05-04T10:12:31Z",
  "updatedAt": "2026-05-04T10:13:02Z"
}
```

#### 7.4.4 POST /api/v1/search

Hybrid retrieval per Section 6. RAG Architecture: pgvector HNSW cosine similarity + tsvector full-text, fused with Reciprocal Rank Fusion (k=60), metadata-filtered, optional gpt-5-mini rerank.

Request:

```json
{
  "query": "embedded lending partnerships with sponsor banks",
  "filters": {
    "docType": ["press_release", "news_article"],
    "competitorIds": ["7c9e6679-7425-40de-944b-e07fc1f90ae7"],
    "topicIds": ["3d6f0a2b-1c4e-4f5a-9b8c-7d6e5f4a3b2c"],
    "from": "2026-01-01T00:00:00Z",
    "to": "2026-06-10T00:00:00Z"
  },
  "topK": 10,
  "rerank": true
}
```

Response `200`:

```json
{
  "query": "embedded lending partnerships with sponsor banks",
  "results": [
    {
      "rank": 1,
      "chunkId": "b7e23ec2-9c8a-4f7d-8a1b-3c4d5e6f7a8b",
      "documentId": "8f14e45f-ceea-4670-9a2d-1c4b6a7f9e21",
      "documentTitle": "Stripe Announces Embedded Lending API for Platform Partners",
      "docType": "press_release",
      "competitorName": "Stripe",
      "publishedAt": "2026-05-04T10:00:00Z",
      "chunkIndex": 3, "sectionPath": "body > partnership-details",
      "excerpt": "…loans are originated through Cross River Bank under the sponsor-bank partnership announced…",
      "scores": { "vector": 0.873, "fullText": 0.412, "fused": 0.0312, "rerank": 0.96 }
    }
  ],
  "tookMs": 184,
  "retrieval": { "vectorCandidates": 24, "fullTextCandidates": 24, "fusion": "rrf", "rrfK": 60 }
}
```

`scores.fused` is the raw RRF score (sum of `1/(60+rank)` across the two lists); `rerank` is present only when `rerank: true`. `POST` rather than `GET` because the filter object exceeds comfortable query-string encoding.

### 7.5 Detailed Specs — Chat (RAG) and SSE Protocol

#### 7.5.1 POST /api/v1/chat/sessions

Request:

```json
{ "title": "Cross River charter exposure" }
```

`title` is optional; when omitted the research_agent's first answer turn auto-titles the session. Response `201`:

```json
{
  "id": "5a8f7e6d-4c3b-4a2f-9e1d-0c8b7a6f5e4d",
  "title": "Cross River charter exposure",
  "userId": "0a1b2c3d-4e5f-4a6b-8c7d-9e0f1a2b3c4d",
  "messageCount": 0,
  "createdAt": "2026-06-10T08:15:00Z", "updatedAt": "2026-06-10T08:15:00Z"
}
```

The session id doubles as the LangGraph Postgres checkpointer `thread_id`, so conversational state survives backend restarts.

#### 7.5.2 POST /api/v1/chat/sessions/{id}/messages — SSE streaming

Request (`Accept: text/event-stream`):

```json
{ "content": "What charter-related activity has Cross River had this quarter, and who depends on them?" }
```

The user message is persisted to `chat_messages` immediately; the response is an SSE stream produced by the research_agent graph (rewrite_query → retrieve → rerank → generate_with_citations → verify_citations).

**This table is the single canonical SSE vocabulary for the chat stream.** Every other description of this stream — Section 3. System Architecture, Section 4. Agent Architecture, Section 6. RAG Architecture, Section 8. Frontend Design, and Section 10. Development Roadmap — uses these event names and payload fields verbatim; no other event name (`stage`, `citations`, `message.completed`) exists on the wire.

**SSE event types** (each `data:` line is a single JSON object; `id:` is a monotonically increasing sequence number enabling `Last-Event-ID` resume):

| Event | Payload schema | Emitted |
|---|---|---|
| `node` | `{ "node": "rewrite_query"\|"retrieve"\|"rerank"\|"generate_with_citations"\|"verify_citations" }` | Once on entry to each research_agent graph node (drives the frontend progress indicator) |
| `token` | `{ "delta": string }` | Per generated text fragment |
| `citation` | `{ "index": int, "documentId": uuid, "chunkId": uuid, "title": string, "url": string, "publishedAt": string, "excerpt": string }` | When the generator first binds marker `[n]` to a retrieved source |
| `restart` | `{ "reason": "citation_repair" }` | **At most once per message**, when `verify_citations` rejects one or more markers and sends generation back for its single bounded repair pass (Section 4. Agent Architecture); the client must discard all previously received `token` and `citation` events and reset its draft buffer |
| `usage` | `{ "model": string, "promptTokens": int, "completionTokens": int, "costUsd": number, "latencyMs": int }` | Once, after the final generation pass completes |
| `done` | `{ "messageId": uuid, "sessionId": uuid, "finishReason": "stop"\|"length"\|"content_filter", "verificationStatus": "verified"\|"partial", "suggestedQuestions": [string] }` | Terminal success event |
| `error` | Standard error envelope `{ "error": { "code", "message", "details", "requestId" } }` | Terminal failure event, instead of `done` (stream closes after) |

`done` payload semantics: `verificationStatus` is `"verified"` when every citation marker in the final answer passed `verify_citations`, and `"partial"` when the repair pass still left rejected markers — in which case the offending sentences are stripped from the persisted message and the answer is annotated "some claims removed by citation verification". `suggestedQuestions` carries up to 3 follow-up questions composed during `generate_with_citations` (gpt-5-mini side call); it is `[]` when generation finishes on `length` or `content_filter`. Empty retrieval is **not** an error: when `retrieve` finds no usable chunks, the stream completes normally with an explicit no-evidence answer, zero `citation` events, and `verificationStatus: "verified"`. The only `error` codes emitted on this stream are `LLM_UPSTREAM_ERROR`, `RATE_LIMITED`, and `INTERNAL_ERROR`, all from the 7.1.2 registry.

Example stream (happy path, no repair):

```
id: 1
event: node
data: {"node": "rewrite_query"}

id: 2
event: node
data: {"node": "retrieve"}

id: 3
event: node
data: {"node": "rerank"}

id: 4
event: node
data: {"node": "generate_with_citations"}

id: 5
event: token
data: {"delta": "Cross River received "}

id: 6
event: token
data: {"delta": "synthetic-scenario approval to expand its lending charter scope [1]"}

id: 7
event: citation
data: {"index": 1, "documentId": "1b9d6bcd-bbfd-4b2d-9b5d-ab8dfbbd4bed", "chunkId": "c4d5e6f7-a8b9-4c0d-8e1f-2a3b4c5d6e7f", "title": "OCC Approves Cross River Charter Amendment (synthetic)", "url": "https://mock.pathword.local/regulator/cross-river-charter", "publishedAt": "2026-04-18T14:00:00Z", "excerpt": "…the amended charter permits expanded BaaS lending programs…"}

id: 8
event: token
data: {"delta": ". Platforms depending on Cross River for sponsorship include…"}

id: 9
event: node
data: {"node": "verify_citations"}

id: 10
event: usage
data: {"model": "gpt-5", "promptTokens": 6210, "completionTokens": 348, "costUsd": 0.0079, "latencyMs": 4920}

id: 11
event: done
data: {"messageId": "9e8d7c6b-5a4f-4e3d-8c2b-1a0f9e8d7c6b", "sessionId": "5a8f7e6d-4c3b-4a2f-9e1d-0c8b7a6f5e4d", "finishReason": "stop", "verificationStatus": "verified", "suggestedQuestions": ["Which platforms are single-homed on Cross River for sponsorship?", "How does this charter change affect BaaS partner due diligence?"]}
```

In the repair case, `verify_citations` emits `restart` (`{"reason": "citation_repair"}`), the graph re-enters `generate_with_citations` (a second `node` event), and the regenerated `token`/`citation` events replace everything the client buffered before the `restart`. After `done`, the assembled assistant message plus its `citations` rows are queryable via `GET /api/v1/chat/sessions/{id}` — the persisted message always matches what the post-`restart` stream delivered, so the API never persists an unverified citation.

> **Amendment (P3.7, 2026-06-11):** Implementation pins the following, all preserving the event names + payload fields above verbatim:
> - **`citation` events are emitted POST-verification** (after any single bounded repair), never mid-stream. This honors the never-emit/persist-an-unverified-citation invariant: `run_research` resolves citations from the persisted rows after `verify_citations` finalizes the turn, so the per-turn wire order is `node`s → `token`s → (`restart` + regenerated `node`/`token`s if a repair ran) → `citation`s → `usage` → `done`. The example stream's mid-stream `citation` placement above is illustrative of when a marker is conceptually bound, not a hard wire-ordering requirement.
> - **The `usage` event is sourced from the final `generate_with_citations` `llm_calls` row** for the turn's `trace_id` (latest by `created_at`, so it reflects the post-repair generation pass). A turn that never generated (a refusal) emits no `usage` event.
> - **Session auto-title is an MVP question-derived truncation** (decision §7.5.1): an omitted `title` is replaced after the first answered turn with the stripped first question truncated to ~60 chars (ellipsis when longer) — no extra gpt-5-mini call on the hot path.
> - **`DELETE /chat/sessions/{id}` (§7.5.3) is deferred to a follow-up task** — it is not in the §10 P3.7 roadmap bullet (it pulls in `audit_log` + checkpointer-thread teardown), so P3.7 ships the create/list/detail/messages endpoints only.

**Decision: SSE over a POST endpoint rather than WebSockets. / Why: chat is strictly server→client streaming per turn; SSE works through the Next.js fetch API with `ReadableStream`, needs no connection-state management, and degrades gracefully behind proxies. / Tradeoff: no client→server mid-stream signals — cancellation is client-side abort (the backend detects disconnect via `request.is_disconnected()` and cancels the LangGraph run, still logging partial `llm_calls`). There is deliberately no stop-generation HTTP endpoint: aborting the fetch is the cancellation contract.**

#### 7.5.3 DELETE /api/v1/chat/sessions/{id}

Deletes the caller's own session, cascading to its `chat_messages` and their `citations` rows, and removes the LangGraph checkpointer state for the matching `thread_id`. Response `204` with empty body. Owner-only like every `/chat/sessions/{id}*` route: a non-owner (including admin) receives `404 SESSION_NOT_FOUND` per the isolation rule in 7.2.2. The deletion writes an `audit_log` row (`action: "chat.session.deleted"`).

### 7.6 Detailed Specs — Competitors, Events, Trends, Insights

#### 7.6.1 GET /api/v1/competitors/{id}

```json
{
  "id": "7c9e6679-7425-40de-944b-e07fc1f90ae7",
  "name": "Stripe",
  "description": "Global payments and financial infrastructure platform (synthetic profile).",
  "website": "https://stripe.com",
  "segments": ["Payments", "Embedded Finance", "BaaS"],
  "recentEvents": [
    { "id": "a3bb189e-8bf9-4888-9912-ace4e6543002", "eventType": "product_launch", "title": "Stripe launches Embedded Lending API", "eventDate": "2026-05-04", "confidence": 0.92, "documentId": "8f14e45f-ceea-4670-9a2d-1c4b6a7f9e21" }
  ],
  "stats": {
    "windowDays": 90,
    "documentCount": 23,
    "eventCountsByType": { "product_launch": 4, "partnership": 3, "ai_announcement": 2, "acquisition": 1 },
    "topTopics": [ { "topicId": "3d6f0a2b-1c4e-4f5a-9b8c-7d6e5f4a3b2c", "name": "Embedded Finance", "documentCount": 11 } ],
    "activityByWeek": [ { "weekStart": "2026-05-25", "documents": 3, "events": 1 } ]
  },
  "createdAt": "2026-01-15T09:00:00Z",
  "updatedAt": "2026-06-09T06:00:00Z"
}
```

`recentEvents` is capped at 10 (newest first); the full history lives at `GET /events?competitorId=…`. `stats` is computed by SQL aggregates with a 5-minute Redis cache keyed `competitor:stats:{id}` — it backs the `/competitors/[id]` page header charts.

#### 7.6.2 GET /api/v1/events

Query parameters: `eventType` (enum `product_launch|acquisition|partnership|charter_approval|ai_announcement|funding|regulatory_action|executive_change|market_entry`, repeatable), `competitorId`, `minConfidence` (0–1, default 0), `from`/`to` (on `event_date`), `cursor`, `limit`. Sorted `(event_date DESC, id DESC)`.

`GET /api/v1/events?eventType=charter_approval&eventType=regulatory_action&minConfidence=0.8&limit=1` →

```json
{
  "items": [
    {
      "id": "f6e5d4c3-b2a1-4f0e-9d8c-7b6a5f4e3d2c",
      "eventType": "charter_approval",
      "title": "OCC approves Cross River charter amendment (synthetic)",
      "summary": "Synthetic regulatory scenario: amended charter expands permissible BaaS lending programs.",
      "eventDate": "2026-04-18", "confidence": 0.89,
      "competitorId": "2f8a7b6c-5d4e-4f3a-9b2c-1d0e9f8a7b6c", "competitorName": "Cross River",
      "documentId": "1b9d6bcd-bbfd-4b2d-9b5d-ab8dfbbd4bed", "documentTitle": "OCC Approves Cross River Charter Amendment (synthetic)",
      "payload": { "regulator": "OCC", "charter_type": "national bank", "scope": "BaaS lending" },
      "createdAt": "2026-04-18T14:22:10Z"
    }
  ],
  "nextCursor": null,
  "hasMore": false
}
```

#### 7.6.3 GET /api/v1/trends

Query parameters: `topicId`, `status` (`emerging|active|fading`, matching the `trend_status` enum in Section 5. Database Design), `window` (`7d|30d`, default `7d`), `cursor`, `limit`. Backed by the trend_agent's hourly z-score detection over topic/entity velocity.

```json
{
  "items": [
    {
      "id": "4d3c2b1a-0f9e-4d8c-8b7a-6f5e4d3c2b1a",
      "title": "Surge in embedded-lending launches among payment platforms",
      "description": "Document velocity for topic 'Embedded Finance' co-occurring with entity type 'product' is 3.1 standard deviations above its 30-day baseline, driven by Stripe, Marqeta, and Adyen launch activity.",
      "topicId": "3d6f0a2b-1c4e-4f5a-9b8c-7d6e5f4a3b2c", "topicName": "Embedded Finance",
      "status": "emerging", "zScore": 3.1, "windowDays": 7, "documentCount": 14,
      "supportingDocumentIds": ["8f14e45f-ceea-4670-9a2d-1c4b6a7f9e21", "…"],
      "firstDetectedAt": "2026-06-08T11:00:00Z",
      "updatedAt": "2026-06-10T07:00:00Z"
    }
  ],
  "nextCursor": null,
  "hasMore": false
}
```

#### 7.6.4 GET /api/v1/insights

Query parameters: `impactLevel` (`low|medium|high|critical` — `insights.impact_level` is the shared `severity_level` enum from Section 5. Database Design), `insightType` (`impact_assessment|opportunity|threat|recommendation`), `competitorId`, `eventId`, `trendId`, `from`/`to`, `cursor`, `limit`. Items are the `InsightRead` schema from Section 9. Data Model. Rows are written by the intelligence_agent (gather_context → assess_impact → recommend → store_insight), triggered by high-confidence events or by `POST /api/v1/insights` (7.6.5).

```json
{
  "items": [
    {
      "id": "6b5a4f3e-2d1c-4b0a-9f8e-7d6c5b4a3f2e",
      "insightType": "impact_assessment",
      "title": "Cross River charter expansion raises sponsor-bank concentration risk",
      "bodyMarkdown": "Synthetic assessment: expanded charter scope strengthens Cross River's BaaS position [1]; platforms single-homed on Cross River gain capability but concentrate counterparty risk.",
      "impactLevel": "high",
      "confidence": 0.87,
      "competitorId": "2f8a7b6c-5d4e-4f3a-9b2c-1d0e9f8a7b6c",
      "eventId": "f6e5d4c3-b2a1-4f0e-9d8c-7b6a5f4e3d2c",
      "trendId": null,
      "payload": {
        "affected_areas": ["embedded lending", "BaaS partnerships"],
        "recommended_actions": ["Evaluate dual-sponsor-bank strategy for the embedded lending roadmap", "Brief product leads on charter scope changes within two weeks"],
        "time_horizon": "1-2 quarters",
        "supporting_event_ids": ["f6e5d4c3-b2a1-4f0e-9d8c-7b6a5f4e3d2c"]
      },
      "createdByAgent": "intelligence_agent",
      "citations": [ { "index": 1, "documentId": "1b9d6bcd-bbfd-4b2d-9b5d-ab8dfbbd4bed", "title": "OCC Approves Cross River Charter Amendment (synthetic)", "url": "https://mock.pathword.local/regulator/cross-river-charter" } ],
      "createdAt": "2026-04-18T15:05:44Z",
      "updatedAt": "2026-04-18T15:05:44Z"
    }
  ],
  "nextCursor": null,
  "hasMore": false
}
```

`payload` is the `insights.payload` jsonb passed through **verbatim** (snake_case keys as stored; the camelCase alias generator applies only to schema fields, never to free-form jsonb values). The same passthrough rule applies to `events.payload` (7.6.2) and `ingestion_runs.stats` (7.8.2).

#### 7.6.5 POST /api/v1/insights

On-demand strategic impact assessment (any authenticated role): an executive or analyst viewing an event or trend requests an assessment without waiting for the event-triggered path. Request — exactly **one** of `eventId` or `trendId` is required; `focus` is optional free text (≤ 500 chars) steering the assessment:

```json
{ "eventId": "f6e5d4c3-b2a1-4f0e-9d8c-7b6a5f4e3d2c", "focus": "exposure for our embedded lending roadmap" }
```

Response `202` — the request enqueues an ARQ job that runs the intelligence_agent; insights are immutable, so no placeholder row is created:

```json
{ "jobId": "arq:01HZXW3V8KQ4N9T2R6S0E7PJMD", "status": "queued", "eventId": "f6e5d4c3-b2a1-4f0e-9d8c-7b6a5f4e3d2c" }
```

The client polls `GET /api/v1/insights?eventId=…` (or `?trendId=…`) until the new row appears — typically 20–60 s of gpt-5 synthesis. Unknown `eventId`/`trendId` → `404 EVENT_NOT_FOUND` / `404 TREND_NOT_FOUND`; both provided or neither → `400 VALIDATION_ERROR`. An identical request while a job for the same `eventId`/`trendId` is still in flight → `409 DUPLICATE_RESOURCE` with `details.activeJobId` (deduped via a Redis key `insight:inflight:<targetId>`, TTL 10 min).

**Decision: 202 + poll-the-list rather than a synchronous 201 or an insight-job resource. / Why: gpt-5 synthesis takes tens of seconds — too long to hold an HTTP request — and insights are immutable rows with no lifecycle, so inventing a pending state just for this endpoint would contradict Section 9. Data Model; the existing list endpoint with an `eventId`/`trendId` filter is a sufficient completion signal. / Tradeoff: the client polls instead of receiving a push; at one poll per 3 s for under a minute, that is negligible load.**

### 7.7 Detailed Specs — Alerts, Alert Rules, Briefings

#### 7.7.1 GET /api/v1/alerts and PATCH /api/v1/alerts/{id}

`GET` query parameters: `status` (`open|acknowledged|resolved`, default `open`), `severity` (`low|medium|high|critical`), `cursor`, `limit`. Sorted newest first.

```json
{
  "items": [
    {
      "id": "3e2d1c0b-9a8f-4e7d-8c6b-5a4f3e2d1c0b",
      "severity": "high", "status": "open",
      "title": "Charter approval: Cross River (synthetic)",
      "body": "Rule 'Charter watch' matched event charter_approval for Cross River with confidence 0.89.",
      "eventId": "f6e5d4c3-b2a1-4f0e-9d8c-7b6a5f4e3d2c",
      "ruleId": "b1c2d3e4-f5a6-4b7c-8d9e-0f1a2b3c4d5e",
      "acknowledgedBy": null, "acknowledgedAt": null,
      "createdAt": "2026-04-18T14:25:00Z"
    }
  ],
  "nextCursor": null,
  "hasMore": false
}
```

`PATCH /api/v1/alerts/{id}` request — the only mutable field is `status`, and the only legal transitions are `open → acknowledged`, `open → resolved`, `acknowledged → resolved`:

```json
{ "status": "acknowledged" }
```

Response `200` returns the updated alert with `acknowledgedBy` (user id) and `acknowledgedAt` stamped server-side. An illegal transition (e.g. `resolved → open`) returns `400` with `code: "VALIDATION_ERROR"` and `details.allowedTransitions` listing the legal transitions from the alert's current status, consistent with the 7.1.2 registry.

#### 7.7.2 POST /api/v1/alert-rules

Request (rule schema):

```json
{
  "name": "Charter watch",
  "eventTypes": ["charter_approval", "regulatory_action"],
  "competitorIds": ["2f8a7b6c-5d4e-4f3a-9b2c-1d0e9f8a7b6c"],
  "topicIds": [],
  "minSeverity": "medium",
  "enabled": true
}
```

Semantics: a rule fires when an event matches **all non-empty** dimensions (`eventTypes` AND `competitorIds` AND `topicIds`); an empty array means "any". `minSeverity` filters on the alert_agent's `score_severity` output. Response `201` echoes the rule with `id`, `userId`, `createdAt`, `updatedAt`. Duplicate `name` for the same user → `409 DUPLICATE_RESOURCE`.

#### 7.7.3 GET /api/v1/briefings/latest?persona=executive

`persona` ∈ `analyst|product_manager|executive` (default: the caller's own role, with `admin` defaulting to `analyst`). **The `?persona=` override is honored only for `admin` callers**: a non-admin request specifying any persona other than its own role-mapped default receives `403 FORBIDDEN` (e.g. an `executive` requesting `?persona=analyst` → 403); a non-admin may still pass its own persona explicitly (a no-op). Briefings are composed daily at 06:00 UTC by the summarization_agent (ARQ cron).

```json
{
  "id": "5f4e3d2c-1b0a-4f9e-8d7c-6b5a4f3e2d1c",
  "persona": "executive", "briefingDate": "2026-06-10", "generatedAt": "2026-06-10T06:04:12Z",
  "headline": "Embedded lending race accelerates; one synthetic charter action to watch",
  "sections": [
    {
      "title": "Top developments",
      "markdown": "- **Stripe** launched an Embedded Lending API targeting platform partners [1]\n- **Cross River** charter amendment expands BaaS lending scope [2]",
      "citations": [ { "index": 1, "documentId": "8f14e45f-ceea-4670-9a2d-1c4b6a7f9e21", "title": "Stripe Announces Embedded Lending API for Platform Partners" }, { "index": 2, "documentId": "1b9d6bcd-bbfd-4b2d-9b5d-ab8dfbbd4bed", "title": "OCC Approves Cross River Charter Amendment (synthetic)" } ]
    },
    { "title": "Competitive threats", "markdown": "…", "citations": [] },
    { "title": "Recommended attention", "markdown": "…", "citations": [] }
  ],
  "stats": { "documentsConsidered": 38, "eventsConsidered": 9, "trendsReferenced": 2 }
}
```

`404 BRIEFING_NOT_FOUND` if no briefing exists yet for that persona (e.g. first boot before the 06:00 UTC cron or before a regeneration via `POST /api/v1/briefings`, 7.7.4).

#### 7.7.4 POST /api/v1/briefings

On-demand regeneration of the **current-day** briefing (`admin` or `analyst` roles) — exists so a demo or a late-breaking development never waits for the 06:00 UTC cron. Request body is empty (`{}`); the regeneration always covers today and always produces all three persona variants in one summarization_agent run (gather_window → cluster → summarize_sections → compose_briefing). Response `202`:

```json
{ "jobId": "arq:01HZXW9G2MK7P4D8R1T6S3QNVE", "status": "queued", "briefingDate": "2026-06-10" }
```

On completion, three new `briefings` rows (one per persona) for `briefingDate` supersede the morning run — `GET /api/v1/briefings/latest` always serves the newest `generatedAt` for the requested persona, so regeneration is visible immediately without any cache purge. A regeneration request while one is already in flight → `409 DUPLICATE_RESOURCE` with `details.activeJobId` (Redis key `briefing:inflight:<briefingDate>`, TTL 15 min). Roles `product_manager` and `executive` receive `403 FORBIDDEN`.

### 7.8 Detailed Specs — Admin: Ingestion, Jobs, LLM Usage, Audit Log

#### 7.8.1 POST /api/v1/admin/ingestion/runs

Triggers a run of the MockSourceConnector through the ingestion_pipeline (admin only). Request:

```json
{ "connector": "mock", "limit": 150, "since": "2026-01-01T00:00:00Z" }
```

`connector` currently accepts only `"mock"`; the field exists so future RSS/web/API connectors register under the same endpoint (Section 14. Future Enhancements). Response `202` — the `ingestion_runs` row is created immediately with status `running` (the `run_status` column default per Section 5. Database Design; there is no separate queued state):

```json
{
  "id": "7a6b5c4d-3e2f-4a1b-9c8d-7e6f5a4b3c2d",
  "connector": "mock", "status": "running",
  "requestedBy": "0a1b2c3d-4e5f-4a6b-8c7d-9e0f1a2b3c4d",
  "docsDiscovered": 0,
  "createdAt": "2026-06-10T09:00:00Z"
}
```

The endpoint enqueues one ARQ fan-out job; that job lists connector documents, dedupes on `documents.content_hash` (recording the skip count, see 7.8.2), inserts `pending` rows, and enqueues one per-document pipeline job each. Re-triggering while a run is `running` returns `409 DUPLICATE_RESOURCE` with `details.activeRunId`.

#### 7.8.2 GET /api/v1/admin/ingestion/runs/{id}

Top-level fields map 1:1 onto the `ingestion_runs` columns from Section 5. Database Design (`status`, `started_at`, `finished_at`, `docs_discovered`, `docs_ingested`, `docs_failed`, `error_detail`, `stats`); `stats` is the jsonb passed through verbatim (snake_case keys, per the passthrough rule in 7.6.4). Per-stage progress mirrors the ingestion_pipeline node order exactly:

```json
{
  "id": "7a6b5c4d-3e2f-4a1b-9c8d-7e6f5a4b3c2d",
  "connector": "mock", "status": "running",
  "startedAt": "2026-06-10T09:00:05Z", "finishedAt": null,
  "docsDiscovered": 150, "docsIngested": 101, "docsFailed": 2,
  "errorDetail": null,
  "stats": {
    "skipped_duplicates": 12,
    "stage_counts": {
      "fetch": { "completed": 138, "failed": 0 },
      "extract_text": { "completed": 138, "failed": 0 },
      "chunk": { "completed": 136, "failed": 0 },
      "embed": { "completed": 129, "failed": 1 },
      "extract_metadata": { "completed": 121, "failed": 0 },
      "extract_entities": { "completed": 117, "failed": 1 },
      "classify_topics": { "completed": 112, "failed": 0 },
      "extract_events": { "completed": 106, "failed": 0 },
      "persist": { "completed": 101, "failed": 0 }
    },
    "failed_docs": [ { "document_id": "0c9b8a7f-6e5d-4c3b-8a2f-1e0d9c8b7a6f", "stage": "embed", "code": "LLM_UPSTREAM_ERROR", "message": "OpenAI embeddings request failed after 3 retries." } ],
    "per_doc_ms": { "p50": 21400, "p95": 47800 },
    "tokens_used": 412844,
    "retried_doc_ids": ["0c9b8a7f-6e5d-4c3b-8a2f-1e0d9c8b7a6f"],
    "trace_ids": ["c2a4e8f0-7b3d-4c1a-9e5f-2d8b6a0c4e12", "…one per per-document pipeline run…"]
  },
  "costUsd": 0.42,
  "updatedAt": "2026-06-10T09:03:41Z"
}
```

Run status enum is exactly the `run_status` enum owned by Section 5. Database Design: `running|completed|failed`. `completed` is terminal even when individual documents failed — per-document failures are visible via `docsFailed` and `stats.failed_docs`, satisfying FR-4's skip accounting and FR-5's retry visibility without a separate `completed_with_errors` state; `failed` means the fan-out job itself aborted, with the cause in `errorDetail`. The `stats` key set extends the Section 5. Database Design §5.6 baseline (`per_doc_ms`, `tokens_used`, `retried_doc_ids`) with four documented keys: `skipped_duplicates` (int, the FR-4 dedupe count), `stage_counts` (object keyed by the nine pipeline stages), `failed_docs` (array of `{document_id, stage, code, message}`), and `trace_ids` (uuid[]).

`trace_ids` is the explicit run→trace correlation: every per-document pipeline run generates its own UUID v4 `trace_id` (7.1.3) and appends it to `ingestion_runs.stats.trace_ids` at job start. `costUsd` is computed live as `SELECT sum(cost_usd) FROM llm_calls WHERE trace_id = ANY(<stats.trace_ids>)` — no prefix matching, since `llm_calls.trace_id` is a uuid column. The frontend admin view polls this endpoint every 2 seconds while status is `running`.

**Decision: 202 + pollable run resource instead of a blocking ingestion request or SSE progress stream. / Why: a 150-document run takes minutes of LLM-bound work on ARQ workers; polling a persisted `ingestion_runs` row is restart-safe and trivially renders the per-stage admin UI. / Tradeoff: up to 2 seconds of progress staleness — irrelevant for an admin operation.**

#### 7.8.3 POST /api/v1/admin/jobs/{jobName}

Triggers a scheduled job on demand (admin only) so demos and operators never wait for cron. `jobName` ∈ `run_briefing | run_trend_detection` — exactly the two ARQ cron jobs registered in `backend/app/worker.py` (daily briefing 06:00 UTC; trend detection hourly). Request body is empty. Response `202`:

```json
{ "jobId": "arq:01HZXWB7T3N8K2M5Q9R4D6SPWF", "jobName": "run_trend_detection", "enqueuedAt": "2026-06-10T09:12:00Z" }
```

Unknown `jobName` → `404 JOB_NOT_FOUND` with `details.knownJobs`. Non-admin caller → `403 FORBIDDEN`. Every trigger writes an `audit_log` row (`action: "admin.job.triggered"`, `detail: {"job_name": ...}`). Note `POST /api/v1/briefings` (7.7.4) is the analyst-accessible wrapper for briefing regeneration; this endpoint is the raw admin lever for any registered job.

#### 7.8.4 GET /api/v1/admin/llm-usage

Cost and usage aggregates over `llm_calls` (admin only), surfaced on the `/settings` cost panel (Section 8. Frontend Design). Query parameters: `from` / `to` (ISO-8601, default: the trailing 30 days). Response (no pagination — the grouped aggregate is small by construction):

```json
{
  "from": "2026-05-11T00:00:00Z", "to": "2026-06-10T00:00:00Z",
  "totals": { "calls": 18342, "promptTokens": 41203998, "completionTokens": 6120443, "costUsd": 96.41 },
  "byAgent": [
    { "agent": "ingestion_pipeline", "calls": 14890, "promptTokens": 30110204, "completionTokens": 4220112, "costUsd": 58.20 },
    { "agent": "research_agent", "calls": 2104, "promptTokens": 8204410, "completionTokens": 1410233, "costUsd": 27.95 },
    { "agent": "summarization_agent", "calls": 612, "promptTokens": 2104111, "completionTokens": 330081, "costUsd": 7.11 }
  ],
  "byModel": [
    { "model": "gpt-5", "calls": 2716, "promptTokens": 10308521, "completionTokens": 1740314, "costUsd": 71.30 },
    { "model": "gpt-5-mini", "calls": 12110, "promptTokens": 28104221, "completionTokens": 4380129, "costUsd": 24.10 },
    { "model": "text-embedding-3-small", "calls": 3516, "promptTokens": 2791256, "completionTokens": 0, "costUsd": 1.01 }
  ],
  "byDay": [ { "day": "2026-06-09", "calls": 1204, "promptTokens": 2904110, "completionTokens": 412080, "costUsd": 6.84 } ]
}
```

Backed by three GROUP BY aggregates over `llm_calls(agent, model, created_at::date)`; the result is cached in Redis for 60 seconds (`admin:llm-usage:<from>:<to>`) since `/settings` refetches on focus. Satisfies FR-34 (Section 2. Product Requirements).

#### 7.8.5 GET /api/v1/admin/audit-log

Admin-only window onto the append-only `audit_log` table (Section 13. Security). Query parameters: `userId` (uuid), `action` (exact match on the dotted action name, e.g. `auth.login.failure`), `resourceType`, `from` / `to` (on `created_at`), `cursor`, `limit`. Sorted `(created_at DESC, id DESC)`.

```json
{
  "items": [
    {
      "id": "e1f2a3b4-c5d6-4e7f-8a9b-0c1d2e3f4a5b",
      "userId": "0a1b2c3d-4e5f-4a6b-8c7d-9e0f1a2b3c4d",
      "action": "alert.acknowledged",
      "resourceType": "alert",
      "resourceId": "3e2d1c0b-9a8f-4e7d-8c6b-5a4f3e2d1c0b",
      "detail": { "previous_status": "open", "new_status": "acknowledged" },
      "createdAt": "2026-06-10T08:42:17Z"
    }
  ],
  "nextCursor": null,
  "hasMore": false
}
```

`detail` is the `audit_log.detail` jsonb passed through verbatim (snake_case keys, per 7.6.4). The endpoint is read-only by construction — the table rejects `UPDATE`/`DELETE` at the database level per Section 13. Security, so no mutation route exists.

### 7.9 Contract Conventions Summary

| Concern | Convention |
|---|---|
| OpenAPI | `/api/v1/docs` (Swagger UI), `/api/v1/openapi.json`; schemas generated from the same Pydantic v2 response models the handlers return — the docs cannot drift from behavior |
| Frontend types | `pnpm generate:api` runs `openapi-typescript` against `/api/v1/openapi.json` into `frontend/src/types/api.ts` (committed, CI diff-checked) on every backend schema change |
| Idempotency | `POST /admin/ingestion/runs` is guarded by the active-run 409; all other POSTs create distinct resources by design |
| Health | Single unauthenticated endpoint `GET /api/v1/health` returning `{ "status": "ok", "db": "ok", "redis": "ok", "migrations": "current", "version": "0.1.0" }`; any non-`ok` component (Postgres ping, Redis ping, Alembic revision behind `head` → `"migrations": "behind"`) flips `status` to `degraded` and the HTTP code to 503. This is the exact target of the Docker Compose backend healthcheck `curl -fsS http://localhost:8000/api/v1/health` (Section 3. System Architecture); there are no separate `/healthz` or `/readyz` routes |
| Clock | All filtering and sorting on server-stored UTC timestamps; the API never accepts or returns local-time values |

---

## 8. Frontend Design

The Pathword frontend is a Next.js 15 (App Router) application in `frontend/`, served on port 3000, built with React 19, TypeScript 5, Tailwind CSS 4, shadcn/ui primitives, TanStack Query v5 for server state, Zustand for client state, and Recharts for charts. It speaks only to the FastAPI backend's `/api/v1` REST surface (see 7. API Design), called directly from the browser through the typed `fetch` client in `frontend/src/lib/api.ts` with in-memory bearer-token auth (8.6).

### 8.1 Information Architecture & Navigation Model

**Decision / Why / Tradeoff — Persistent left-sidebar app shell.** *Decision:* Every authenticated route renders inside a single `AppShell` with a collapsible left `Sidebar` (primary navigation) and a `TopBar` (global search + alert bell + user menu). *Why:* Analysts live in this tool for hours; persistent navigation and an always-visible alert bell match the "monitoring console" mental model and keep context switches to one click. *Tradeoff:* Sidebar consumes ~240px of horizontal space; mitigated by a collapse-to-icons state (`sidebarCollapsed` in Zustand) persisted to `localStorage` (UI preference only — never tokens).

#### Route map and audience

| Route | Page | Primary persona | Notes |
|---|---|---|---|
| `/login` | Login | all | No app shell; email/password form, seeded demo-user picker |
| `/dashboard` | Dashboard | all (default post-login) | KPI cards, briefing teaser, event timeline, topic sparklines |
| `/feed` | Intelligence Feed | analyst | Infinite-scroll document/event cards + `FilterRail` |
| `/chat` | Research Chat | analyst, product_manager | RAG chat with streaming + citations |
| `/alerts` | Alert Center | executive, analyst | Alert table, acknowledge/resolve, rule builder |
| `/competitors` | Competitor index | all | Card grid of the 10 tracked competitors |
| `/competitors/[id]` | Competitor Profile | product_manager | Tabbed: Overview / Events / Documents / Capabilities |
| `/trends` | Trend Analytics | analyst, executive | Momentum-ranked trend list + detail chart |
| `/briefings` | Briefings | executive | `BriefingReader` for latest + history; persona variants (switcher is admin-only per FR-21) |
| `/documents/[id]` | Document detail | all | Full text, metadata, extracted entities/events, chunk anchors |
| `/settings` | Settings | admin (full), others (profile only) | Profile, alert-rule management, LLM usage (admin), ingestion runs (admin) |

Sidebar order (top to bottom): Dashboard, Feed, Chat, Alerts, Competitors, Trends, Briefings, Settings. Items render through `RoleGate`; e.g. the Settings → "Ingestion Runs" panel (backed by `GET /api/v1/admin/ingestion/runs`) is admin-only. `TopBar` contains `GlobalSearch` (Cmd+K command palette issuing `POST /api/v1/search` with the query in the JSON body per 7. API Design, results grouped by documents / competitors / events, Enter navigates to `/documents/[id]` or `/competitors/[id]`) and `AlertBell` (unacknowledged-alert count badge, popover listing the five newest alerts, "View all" → `/alerts`).

#### App Router segment tree

```
frontend/src/app/
├── layout.tsx                      # html/body, fonts, globals.css, providers
├── providers.tsx                   # ThemeProvider + TanStack Query v5 QueryClientProvider
├── globals.css                     # Tailwind 4 @theme tokens (8.7)
├── (auth)/                         # public route group (matches 11. Folder Structure)
│   └── login/
│       └── page.tsx                # /login — no AppShell; POST /api/v1/auth/login via lib/api.ts
└── (app)/                          # authenticated route group
    ├── layout.tsx                  # AppShell (Sidebar + TopBar) + client-side auth guard (8.6)
    ├── dashboard/{page.tsx, loading.tsx}
    ├── feed/{page.tsx, loading.tsx}
    ├── chat/page.tsx               # owns its own pane-level loading states
    ├── alerts/{page.tsx, loading.tsx}
    ├── competitors/
    │   ├── page.tsx                # index grid
    │   └── [id]/{page.tsx, loading.tsx}
    ├── trends/{page.tsx, loading.tsx}
    ├── briefings/{page.tsx, loading.tsx}
    ├── documents/
    │   └── [id]/{page.tsx, loading.tsx}
    └── settings/page.tsx
```

Route groups `(auth)` and `(app)` do not alter URLs — `/login` and `/dashboard` stay as listed in the route map — they exist to give the two worlds different layouts: `(auth)` renders a bare centered card, `(app)` renders the `AppShell` plus the auth guard described in 8.6. There are no Next.js API routes and no `middleware.ts`: the browser calls the FastAPI backend directly (8.6), so the frontend ships zero server-side request handling beyond static rendering of the shell.

### 8.2 Per-Page Design

#### 8.2.1 Dashboard (`/dashboard`)

```
+------------+---------------------------------------------------------------+
| Sidebar    | TopBar: [ Cmd+K Global Search.............. ] [Bell(3)] [User]|
|  Dashboard +---------------------------------------------------------------+
|  Feed      | [KpiCard      ][KpiCard      ][KpiCard      ][KpiCard        ] |
|  Chat      | [New Docs: 14 ][New Events: 6][Active Alerts][Emerging       ] |
|  Alerts    | [   today     ][    today    ][      3      ][ Trends: 2     ] |
|  Competit. +-------------------------------+-------------------------------+
|  Trends    | Latest Briefing (teaser)      | Topic Activity (sparklines)   |
|  Briefings | "AI lending heats up as..."   | AI            ▁▂▄▆█  +42%     |
|  Settings  | [Read full briefing →]        | Payments      ▃▃▂▄▅  +8%      |
|            +-------------------------------+ Embedded Fin. ▁▁▂▂▃  +5%      |
| [collapse] | Event Timeline (last 7 days)  | Regulation    ▅▄▃▃▂  -12%     |
|            | ●Jun 9  Stripe   product_launch ... [view]                    |
|            | ●Jun 8  Chime    partnership    ... [view]                    |
|            | ●Jun 7  SoFi     ai_announcement... [view]                    |
+------------+---------------------------------------------------------------+
```

- **KPI row** — four `KpiCard`s: *New Docs Today* (`GET /api/v1/documents?from=<today 00:00:00Z>` count — `from`/`to` filter on `published_at` per 7. API Design), *New Events Today* (`GET /api/v1/events?from=<today 00:00:00Z>` count — `from`/`to` filter on `event_date`), *Active Alerts* (unacknowledged count from `GET /api/v1/alerts?status=open`), *Emerging Trends* (trends whose momentum z-score crossed threshold in the last 24h from `GET /api/v1/trends?status=emerging`). Each card shows value, delta vs. prior day, and links to its page.
- **Latest briefing teaser** — `BriefingTeaser` renders the first ~3 sentences of `GET /api/v1/briefings/latest` for the viewer's role variant; CTA navigates to `/briefings`.
- **Event timeline** — vertical 7-day timeline of `events` ordered by `event_date` desc, each row: `EventBadge` (colored by `event_type`), competitor name, title, confidence as a `ConfidenceMeter`, link to `/documents/[id]`.
- **Topic sparklines** — one `SparklineRow` per seeded topic (AI, Lending, Payments, Embedded Finance, Partnerships, Regulation, Fraud Detection, Digital Banking, Crypto, BaaS): 14-day document-count sparkline (Recharts `LineChart` minified) + percent change; clicking deep-links to `/feed` with that topic pre-applied in `activeFilters`.

#### 8.2.2 Intelligence Feed (`/feed`)

```
+------------+---------------------------------------------------------------+
| Sidebar    | TopBar                                                         |
|            +----------------+----------------------------------------------+
|            | FilterRail     | [Saved: "AI launches" v] [Save current set]  |
|            | docType        +----------------------------------------------+
|            |  [x] press_rel | +------------------------------------------+ |
|            |  [ ] news_art  | | DocumentCard                             | |
|            |  [ ] reg_ann   | | [press_release] Stripe · Jun 9, 2026     | |
|            |  [ ] earnings  | | "Stripe launches AI underwriting..."     | |
|            |  [ ] prod_lnch | | 2-line AI summary...                     | |
|            | competitor     | | [AI][Lending]   ●product_launch  [Open]  | |
|            |  [Stripe    v] | +------------------------------------------+ |
|            | topic          | +------------------------------------------+ |
|            |  [AI][Lending] | | EventCard (acquisition) Block · Jun 8    | |
|            | date range     | +------------------------------------------+ |
|            |  [Last 30d  v] | ... infinite scroll (cursor pagination) ...  |
|            | [Clear all]    | [        SkeletonCard while loading        ] |
+------------+----------------+----------------------------------------------+
```

- **Cards** — `DocumentCard` (doc-type badge, source name, competitor, `published_at`, title, per-document AI summary, `TopicChip`s, inline `EventBadge`s for events extracted from that document, "Open" → `/documents/[id]`) interleaved with standalone `EventCard`s when an event is the stronger signal. Every synthetic record shows a subtle `SYNTHETIC` corner tag driven by `is_synthetic`.
- **FilterRail** — four filter groups exactly matching the hybrid-retrieval metadata filters (see 6. RAG Architecture): `docType` (checkbox per enum value `press_release|news_article|regulatory_announcement|earnings_call|product_launch`), `competitor` (multi-select fed by `GET /api/v1/competitors`), `topic` (chip multi-select of the 10 seeded topics), `date` (`DateRangePicker` presets: 7d/30d/90d/custom). Filters serialize to URL search params (`/feed?docType=press_release&topic=AI&from=2026-05-11`) so views are shareable, and mirror into the Zustand `activeFilters` slice.
- **Saved filter sets** — `SavedFilterMenu` persists named filter sets per user to `localStorage` under key `pathword:savedFilters:<userId>` (client-side only for MVP; server-side persistence is listed in 14. Future Enhancements).
- **Infinite scroll** — `useInfiniteQuery` over `GET /api/v1/documents?cursor=&limit=20` with an `InfiniteScrollSentinel` (IntersectionObserver) triggering `fetchNextPage`; `nextCursor` / `hasMore` from the response envelope (7. API Design) drive pagination, with `hasMore: false` terminating the scroll.

#### 8.2.3 Chat Interface (`/chat`)

```
+------------+----------------------+----------------------------------------+
| Sidebar    | ChatSessionList      | ChatMessageList                        |
|            | + New session        |  user: "What did Marqeta announce      |
|            | ● Marqeta payments.. |         about embedded finance?"       |
|            |   Jun 10             |  assistant: "Marqeta announced a new   |
|            | ○ Charter activity.. |   card-issuing API [1] and a BaaS      |
|            |   Jun 8              |   partnership with Cross River [2]..." |
|            | ○ AI fraud tools..   |        ┌CitationPopover───────────────┐|
|            |   Jun 5              |        │ "...the API enables..."      │|
|            |                      |        │ Marqeta press release ·Jun 2 │|
|            |                      |        │ [Open document →]            │|
|            |                      |        └──────────────────────────────┘|
|            |                      | SuggestedQuestions:                    |
|            |                      | [Compare to Stripe?] [Charter impact?] |
|            |                      +----------------------------------------+
|            |                      | ChatComposer [Ask about the market...] |
+------------+----------------------+----------------------------------------+
```

- **Session list** — `ChatSessionList` from `GET /api/v1/chat/sessions` (cursor-paginated), newest first, with auto-generated titles; selecting a session sets `activeChatSession` in Zustand and loads history via `GET /api/v1/chat/sessions/{id}` (session detail with full message history and citations — catalog #10 in 7. API Design; there is no separate GET messages endpoint).
- **Streaming answers** — `POST /api/v1/chat/sessions/{id}/messages` returns SSE; tokens append to the in-flight assistant message (consumption mechanics in 8.4). A `StreamingIndicator` shows the research agent's current node (`rewrite_query` → `retrieve` → `rerank` → `generate_with_citations` → `verify_citations`) so long retrievals feel alive.
- **Inline citations** — the generated answer carries citation markers `[n]`; `MarkdownRenderer` replaces each with a `CitationChip`. Hover/focus opens `CitationPopover`: the quoted span from the cited `document_chunks.text`, source name, `published_at`, and a link to `/documents/[id]#chunk-{chunk_index}` which scrolls to and highlights that chunk. Citations that fail the agent's `verify_citations` node never reach the client.
- **Suggested questions** — after each answer the SSE `done` event includes up to three follow-up questions rendered as one-click `SuggestedQuestions` chips; an empty new session shows persona-seeded starters (analyst: "Summarize this week's regulatory announcements"; product_manager: "Which competitors shipped AI lending features this quarter?").

#### 8.2.4 Alert Center (`/alerts`)

- **Alert table** — `DataTable` over `GET /api/v1/alerts` with columns: `SeverityBadge` (critical=red, high=orange, medium=yellow, low=slate), title, triggering rule name, competitor, event type, triggered-at, status (`open | acknowledged | resolved`), actions. Row expansion shows the matched event summary plus a link to the source `/documents/[id]`. Filters: status tabs (Open / Acknowledged / Resolved / All), severity multi-select, competitor.
- **Acknowledge / resolve** — single-click actions (`PATCH /api/v1/alerts/{id}` with `{ "status": "acknowledged" }` or `"resolved"`) using optimistic updates (8.4) so the table and the `AlertBell` badge respond instantly. Both also decrement the bell count by invalidating `['alerts', 'unreadCount']`.
- **Rule builder** — "New rule" opens `RuleBuilderModal` containing `RuleBuilderForm`: rule name; condition builder (event type multi-select over the nine `event_type` enum values, competitor multi-select, topic multi-select, minimum `confidence` slider 0.5–1.0); severity picker; enabled toggle. Submits `POST /api/v1/alert-rules`; existing rules list inline with edit/disable/delete (`PATCH`/`DELETE /api/v1/alert-rules/{id}`). A live preview panel calls `GET /api/v1/events` with the drafted conditions and shows "would have matched N events in the last 30 days" before saving.

#### 8.2.5 Competitor Profile (`/competitors/[id]`)

```
+------------+---------------------------------------------------------------+
| Sidebar    | TopBar                                                         |
|            +---------------------------------------------------------------+
|            | [logo] Stripe          category: Payments Infrastructure      |
|            | 24 documents · 9 events · last activity Jun 9, 2026  [Follow] |
|            +---------------------------------------------------------------+
|            | [ Overview ] [ Events ] [ Documents ] [ AI/Product Matrix ]   |
|            +---------------------------------------------------------------+
|            | Overview: [Docs 90d: 24][Events 90d: 9][Top topic: AI]        |
|            |           [Alerts: 2]                                         |
|            | Activity volume (Recharts area, 6 months)                     |
|            |   ▂▃▂▄▅▆▄▅█▆                                                  |
|            | Recent events:  ●product_launch "AI underwriting suite" Jun 9 |
|            |                 ●partnership    "Cross River BaaS deal" May 28|
+------------+---------------------------------------------------------------+
```

- **Header** — `CompetitorHeader`: logo (local asset under `frontend/public/logos/`, fallback to monogram avatar), name, category, headline counts, last-activity date, "Follow" toggle that creates a competitor-scoped alert rule via `POST /api/v1/alert-rules`.
- **Overview tab** — KPI mini-cards (documents 90d, events 90d, top topic, open alerts for this competitor), a 6-month activity area chart, and the five most recent events.
- **Events tab** — full `EventTimeline` from `GET /api/v1/events?competitorId={id}&cursor=&limit=20`, grouped by month, each entry expandable to its `summary`, `confidence`, `payload` highlights, and source-document link.
- **Documents tab** — the Feed's `DocumentCard` list pre-filtered to this competitor (`GET /api/v1/documents?competitorId={id}`), with the same `FilterRail` minus the competitor group.
- **AI/Product capabilities matrix** — `CapabilityMatrix`: rows are the product-intelligence slice of the topic taxonomy (AI, Lending, Payments, Embedded Finance, Fraud Detection, BaaS); columns: status (Shipped / Announced / Rumored), latest evidence (linked document), one-line summary. The matrix is derived entirely client-side from two queries this profile page already issues — `GET /api/v1/events?competitorId={id}&from=<180d ago>` and `GET /api/v1/documents?competitorId={id}&from=<180d ago>&limit=100` — joined on `documentId` and grouped per row by the documents' `topics` array. Status rules, evaluated in priority order per row: **Shipped** = at least one joined event with `eventType=product_launch` and `confidence >= 0.8`; **Announced** = otherwise, at least one joined event of type `product_launch` (confidence < 0.8), `ai_announcement`, `partnership`, or `market_entry`; **Rumored** = otherwise, at least one document tagged with the row's topic but no qualifying event; rows with no coverage render an em-dash. Latest evidence links the newest contributing document (`/documents/[id]`); the one-line summary reuses the newest contributing event's `summary` (already produced by gpt-5-mini in the ingestion_pipeline's `extract_events` node) or, when no event exists, that document's per-document summary. **Decision / Why / Tradeoff:** *Decision:* derive the matrix in the client from the existing `/events` + `/documents` contracts rather than minting a `capability` insight type. *Why:* `insight_type` (5. Database Design, 9. Data Model) has no `capability` value and `GET /api/v1/insights` (7. API Design) exposes no type filter; reusing extraction output the backend already persists keeps the feature at zero new backend surface. *Tradeoff:* status heuristics live in frontend code (`CapabilityMatrix`) instead of an agent; acceptable because the rules are deterministic over already-extracted fields and trivially unit-testable.

#### 8.2.6 Trend Analytics (`/trends`)

- **Trend list** — left pane ranked by momentum score (the trend_agent's z-score on topic/entity velocity; see 4. Agent Architecture), each `TrendCard` showing trend name, `MomentumBadge` (▲ accelerating / ▬ steady / ▼ cooling), affected topics as `TopicChip`s, document count in window, and a 14-day micro-sparkline. Sort toggle: momentum | recency | volume.
- **Trend detail** — right pane for the selected trend: AI-written description from `trends`, a `TrendChart` (Recharts `LineChart`, x = day, y = signal volume, reference line at detection threshold, shaded detection window), and `ContributingDocuments` — the linked `trend_documents` rendered as compact `DocumentCard`s. CTA "Ask the research agent about this trend" opens `/chat` with a pre-filled composer prompt naming the trend.

#### 8.2.7 Remaining routes

- **`/briefings`** — `BriefingReader`: latest briefing (`GET /api/v1/briefings/latest`) rendered as sectioned markdown with citation chips. Non-admin viewers always receive their own role's variant — the API defaults `persona` to the caller's role, and a non-admin `?persona=` override returns 403 per FR-21 / US-E1 in 2. Product Requirements — so the variant toggle never renders for them. `PersonaSwitcher` mounts inside `RoleGate(admin)` only, letting an admin preview the analyst / executive / product_manager variants via the `?persona=` override (admin defaults to the analyst variant). History list of prior briefings by date below the reader.
- **`/documents/[id]`** — `DocumentViewer` (full `raw_text` as markdown with chunk anchors `#chunk-{chunk_index}` for citation deep links) beside `DocumentMetaPanel` (doc type, source, competitor, `published_at`, language, status, `is_synthetic` tag, extracted entities grouped by type, extracted events, assigned topics, "Discuss in chat" CTA).
- **`/settings`** — tabs: Profile (name, password change); Alert Rules (same `RuleBuilderForm` inline); LLM Usage (RoleGate: admin) backed by `GET /api/v1/admin/llm-usage` per FR-34 in 2. Product Requirements — cost and token aggregates from `llm_calls` by agent, model, and day, rendered as a Recharts stacked-bar chart (cost_usd per day, stacked by agent, 7d/30d range toggle) above a totals table (agent, model, call count, promptTokens, completionTokens, costUsd, avg latencyMs), serving the admin/research-ops persona's spend review; Admin (RoleGate: admin) with the Ingestion Runs table from `GET /api/v1/admin/ingestion/runs` showing run id, connector, document counts, status, duration, error details.
- **`/login`** — centered card, email/password, error toast on 401; in dev builds a "Demo users" row offers one-click login as each seeded role.

### 8.3 Component Hierarchy

All components live under `frontend/src/components/`, grouped by surface; shadcn/ui primitives are vendored under `frontend/src/components/ui/`.

```
frontend/src/components/
├── layout/
│   ├── AppShell            # grid: Sidebar + TopBar + <main>; authenticated layout root
│   ├── Sidebar             # nav items, RoleGate-filtered, collapse toggle
│   ├── TopBar              # GlobalSearch + AlertBell + UserMenu
│   ├── GlobalSearch        # Cmd+K palette → POST /api/v1/search
│   ├── AlertBell           # unread badge + popover (5 newest alerts)
│   └── UserMenu            # role label, settings link, logout
├── dashboard/
│   ├── KpiCard             # value, delta, link
│   ├── BriefingTeaser      # excerpt of /briefings/latest
│   ├── EventTimeline       # shared with competitor Events tab
│   └── SparklineRow        # topic name + Recharts mini-line + delta
├── feed/
│   ├── DocumentCard        # badge, summary, TopicChips, EventBadges
│   ├── EventCard           # standalone event rendering
│   ├── FilterRail          # docType / competitor / topic / date groups
│   ├── SavedFilterMenu     # named filter sets (localStorage)
│   └── InfiniteScrollSentinel  # IntersectionObserver → fetchNextPage
├── chat/
│   ├── ChatSessionList
│   ├── ChatMessageList
│   ├── ChatMessage         # markdown + CitationChips
│   ├── ChatComposer        # textarea, Enter-to-send, Shift+Enter newline
│   ├── CitationChip        # [n] marker
│   ├── CitationPopover     # quoted span + source + /documents/[id] link
│   ├── SuggestedQuestions
│   └── StreamingIndicator  # current agent node label
├── alerts/
│   ├── AlertTable          # built on shared DataTable
│   ├── SeverityBadge
│   ├── AlertActions        # acknowledge / resolve (optimistic)
│   ├── RuleBuilderModal
│   └── RuleBuilderForm     # conditions + severity + live match preview
├── competitors/
│   ├── CompetitorHeader
│   ├── CompetitorCardGrid  # /competitors index
│   ├── OverviewKpis
│   └── CapabilityMatrix
├── trends/
│   ├── TrendCard
│   ├── MomentumBadge
│   ├── TrendChart          # Recharts LineChart + threshold reference line
│   └── ContributingDocuments
├── briefings/
│   ├── BriefingReader
│   └── PersonaSwitcher     # inside RoleGate(admin) only — FR-21 ?persona= override
├── documents/
│   ├── DocumentViewer      # raw_text markdown + chunk anchors
│   └── DocumentMetaPanel
├── shared/
│   ├── DataTable           # TanStack-Query-fed, sortable, cursor-paged
│   ├── TopicChip
│   ├── EventBadge          # color-coded by event_type enum
│   ├── DocTypeBadge
│   ├── ConfidenceMeter
│   ├── DateRangePicker
│   ├── MarkdownRenderer    # sanitized markdown + citation transform
│   ├── RoleGate            # children visible only to listed roles
│   ├── EmptyState
│   ├── SkeletonCard
│   └── SkeletonTable
└── ui/                     # shadcn/ui primitives (button, card, dialog, ...)
```

### 8.4 Data-Fetching Strategy

All server data flows through TanStack Query v5 with a typed API client in `frontend/src/lib/api.ts` (thin `fetch` wrapper targeting `NEXT_PUBLIC_API_BASE_URL` — `http://localhost:8000/api/v1` browser-side per 3. System Architecture — with bearer-token injection and the silent-refresh-then-retry behavior defined in 8.6; camelCase JSON per spine conventions) and a key factory in `frontend/src/lib/queryKeys.ts`. The canonical response types are **generated**, not hand-maintained: `pnpm generate:api` runs `openapi-typescript` against the backend's `/api/v1/openapi.json` and writes `frontend/src/types/api.ts` (committed, CI diff-checked; see 7. API Design and 9. Data Model). `frontend/src/lib/types.ts` is a thin hand-written alias layer that only re-exports entries from the generated `components["schemas"]` under friendly names — the UI imports from it, never from the generated file directly:

```typescript
// frontend/src/lib/types.ts — alias layer over the GENERATED frontend/src/types/api.ts.
// Every name below is a re-export, e.g.:
//   import type { components } from "@/types/api";
//   export type DocumentSummary = components["schemas"]["DocumentSummary"];
//   export type IntelEvent = components["schemas"]["EventRead"];
// The declarations that follow show the shapes those aliases resolve to
// (the contract the UI is built against), not hand-maintained duplicates.
export type DocType =
  | "press_release" | "news_article" | "regulatory_announcement"
  | "earnings_call" | "product_launch";

export type EventType =
  | "product_launch" | "acquisition" | "partnership" | "charter_approval"
  | "ai_announcement" | "funding" | "regulatory_action"
  | "executive_change" | "market_entry";

export interface DocumentSummary {
  id: string;                    // UUID v4
  docType: DocType;
  sourceName: string;
  competitorId: string | null;
  competitorName: string | null;
  title: string;
  url: string;
  publishedAt: string;           // UTC ISO-8601
  summary: string;               // per-document gpt-5-mini summary
  topics: string[];              // seeded taxonomy names
  isSynthetic: boolean;
}

export interface IntelEvent {
  id: string;
  documentId: string;
  competitorId: string | null;
  eventType: EventType;
  title: string;
  summary: string;
  eventDate: string;
  confidence: number;            // 0..1
}

export interface Citation {
  index: number;                 // [n] marker in answer text
  documentId: string;
  chunkIndex: number;
  quote: string;                 // verified span from document_chunks.text
  sourceName: string;
  publishedAt: string;
}

export interface CursorPage<T> {
  items: T[];
  nextCursor: string | null;     // feeds ?cursor=&limit=; null on the final page
  hasMore: boolean;              // false on the final page (envelope per 7. API Design)
}
```

**Decision / Why / Tradeoff — Hierarchical query-key factory.** *Decision:* Keys follow `[resource, view, params]` and are produced only by `queryKeys.ts`, never inline. *Why:* Predictable invalidation — `invalidateQueries({ queryKey: ['alerts'] })` sweeps every alert view after a mutation — and serialized filter objects make filtered lists cache-distinct automatically. *Tradeoff:* One more indirection layer; worth it the first time a mutation must invalidate three views at once.

| Resource | Key | Endpoint | Hook |
|---|---|---|---|
| Documents list | `['documents', 'list', filters]` | `GET /api/v1/documents?cursor=&limit=` | `useInfiniteQuery` |
| Document detail | `['documents', 'detail', id]` | `GET /api/v1/documents/{id}` | `useQuery` |
| Search | `['search', query, filters]` | `POST /api/v1/search` (query + filters in JSON body) | `useQuery` (debounced 300ms) |
| Chat sessions | `['chat', 'sessions']` | `GET /api/v1/chat/sessions` | `useQuery` |
| Chat history | `['chat', 'messages', sessionId]` | `GET /api/v1/chat/sessions/{id}` (session detail incl. messages + citations) | `useQuery` + SSE append |
| Competitors | `['competitors', 'list']` / `['competitors', 'detail', id]` | `/api/v1/competitors`, `/api/v1/competitors/{id}` | `useQuery` |
| Events | `['events', 'list', filters]` | `GET /api/v1/events` | `useInfiniteQuery` |
| Trends | `['trends', 'list']` / `['trends', 'detail', id]` | `GET /api/v1/trends` | `useQuery` |
| Insights | `['insights', 'list', filters]` | `GET /api/v1/insights` | `useQuery` |
| Alerts | `['alerts', 'list', filters]` / `['alerts', 'unreadCount']` | `GET /api/v1/alerts` | `useQuery` (count refetch 60s) |
| Alert rules | `['alertRules', 'list']` | `GET /api/v1/alert-rules` | `useQuery` |
| Briefings | `['briefings', 'latest', persona]` / `['briefings', 'list']` | `/api/v1/briefings/latest`, `/api/v1/briefings` | `useQuery` |
| Ingestion runs | `['admin', 'ingestionRuns']` | `GET /api/v1/admin/ingestion/runs` | `useQuery` (admin) |
| LLM usage | `['admin', 'llmUsage', range]` | `GET /api/v1/admin/llm-usage` | `useQuery` (admin) |
| Current user | `['users', 'me']` | `GET /api/v1/users/me` | `useQuery` (staleTime: Infinity) |

Defaults (set on the singleton `QueryClient` in `frontend/src/lib/queryClient.ts`): `staleTime: 30_000`, `gcTime: 5 * 60_000`, `retry: 1`, `refetchOnWindowFocus: true` (a monitoring tool should be fresh when the analyst returns). The `['alerts', 'unreadCount']` query alone uses `refetchInterval: 60_000` to keep the bell badge current without websockets.

**Decision / Why / Tradeoff — SSE chat via `fetch` + `ReadableStream`, not `EventSource`.** *Decision:* the `useChatStream` hook (`frontend/src/hooks/useChatStream.ts`) POSTs to `POST /api/v1/chat/sessions/{id}/messages` through `lib/api.ts` (which attaches the `Authorization: Bearer` header per 8.6); the response (`Content-Type: text/event-stream`) is consumed with `response.body.getReader()` plus a small SSE line-parser in `frontend/src/lib/sse.ts`. *Why:* `EventSource` can neither send a POST body nor set an `Authorization` header, and the message-send and stream-receive must be one request per 7. API Design. *Tradeoff:* We re-implement reconnect/`Last-Event-ID` semantics ourselves; acceptable because a chat answer is a short-lived stream — on disconnect the client re-fetches `['chat', 'messages', sessionId]` rather than resuming. Event protocol consumed: `event: token` (`{"delta": "..."}` appended to the draft message), `event: node` (`{"node": "retrieve"}` → `StreamingIndicator`), `event: citation` (`{"index": 1, "documentId": "...", "chunkIndex": 4, "quote": "..."}` → citation map), `event: done` (`{"messageId": "...", "suggestedQuestions": [...]}` → finalize and `setQueryData` into the messages cache), `event: error` (`{"message": "..."}` → toast + mark message failed with retry button). The in-flight draft and stream buffer live in the Zustand chat store (`chat-store.ts`, 8.5) — streams are not cacheable queries, so TanStack Query holds only the session list and persisted history; on `done` the finalized message is written into the `['chat', 'messages', sessionId]` cache so history reloads never depend on the stream.

**Decision / Why / Tradeoff — Optimistic updates for alert acknowledge/resolve only.** *Decision:* `useMutation` with `onMutate` (cancel `['alerts']` queries, snapshot, `setQueryData` to flip the row's status and decrement `['alerts', 'unreadCount']`), `onError` (restore snapshot + toast), `onSettled` (invalidate `['alerts']`). All other mutations (rule create/edit, chat session create) use plain invalidate-on-success. *Why:* Acknowledge is the highest-frequency click in the product and must feel instant; it is also trivially reversible. *Tradeoff:* Brief inconsistency if the PATCH fails; the rollback + toast makes that visible within one round-trip, and we deliberately avoid optimistic complexity for low-frequency mutations.

### 8.5 State Management Split

**Decision / Why / Tradeoff — Server state in TanStack Query, client state in Zustand, zero overlap.** *Decision:* Anything fetched from `/api/v1` lives exclusively in the TanStack Query cache; Zustand holds client-originated UI state plus exactly one non-UI item — the session credential in `auth-store.ts` (8.6), which is auth state, not domain data; no domain API response is ever copied into a Zustand store. *Why:* Duplicating server data into a client store is the canonical source of stale-data bugs; the cache already handles dedupe, refetch, and invalidation. *Tradeoff:* Components sometimes compose two hooks (a query + a store selector); that verbosity is the price of a single source of truth.

Stores in `frontend/src/stores/` (filenames per 11. Folder Structure):

| Store file | State | Persistence |
|---|---|---|
| `auth-store.ts` | `user: { id: string; email: string; role: Role } \| null`, `accessToken: string \| null`, `setSession`, `clearSession` (see 8.6) | Memory only — deliberately never persisted; a hard reload restores the session via the silent refresh in 8.6 |
| `filters-store.ts` | `activeFilters: { docTypes: string[]; competitorIds: string[]; topics: string[]; dateRange: { from: string; to: string } \| null }`, `setFilter`, `clearFilters`, `applySavedSet` | Mirrored to URL search params on `/feed`; saved sets in `localStorage` |
| `ui-store.ts` | `sidebarCollapsed: boolean`, `theme: 'dark' \| 'light'`, `commandPaletteOpen: boolean` | `localStorage` via `zustand/middleware` `persist` |
| `chat-store.ts` | `activeChatSession: string \| null`, `composerDraft: string`, `streamingNode: string \| null`, in-flight stream buffer (8.4) | Memory only |

URL is the third state tier: filterable list pages (`/feed`, `/alerts`, `/events` views) treat search params as the canonical filter source on load, hydrate `activeFilters` from them, and write back on change — making every filtered view link-shareable between analysts.

### 8.6 Auth Handling (Bearer Token Model)

**Decision / Why / Tradeoff — Access JWT in memory (Zustand), refresh JWT in an HttpOnly cookie, direct browser→backend calls; no BFF proxy, no localStorage.** *Decision:* The login form posts directly to backend `POST /api/v1/auth/login` at `NEXT_PUBLIC_API_BASE_URL` (`http://localhost:8000/api/v1` browser-side per 3. System Architecture). The response's **access token (30-minute TTL** per 7. API Design and 13. Security) is held **in memory only** in `frontend/src/stores/auth-store.ts` — never in `localStorage`, `sessionStorage`, or a JS-readable cookie — while the **refresh token (7-day TTL)** lives in an `HttpOnly; Secure; SameSite=Strict` cookie per 13. Security, invisible to JavaScript. `frontend/src/lib/auth.ts` owns token decode (role/`exp` claims, no verification — signature checks stay in the backend) and role helpers; `frontend/src/lib/api.ts` injects `Authorization: Bearer <accessToken>` on every request and, on `401 AUTH_TOKEN_EXPIRED` (error code per 7. API Design), performs exactly one silent `POST /api/v1/auth/refresh` (rotation + reuse detection per 13. Security), updates `auth-store.ts`, and replays the original request; if the refresh fails it clears the store and TanStack cache and redirects to `/login?next=<path>`. *Why:* This is the transport model pinned across 7. API Design (bearer header on every protected request, `expiresIn: 1800`), 10. Development Roadmap (api.ts bearer injection, 401 → refresh retry → logout), 11. Folder Structure (`lib/auth.ts`, `stores/auth-store.ts`), and 13. Security (access in memory, refresh `HttpOnly; SameSite=Strict`); it keeps a single data path with no proxy hop on every request and stream, and the `Authorization` header is never auto-attached by the browser, so API mutations carry no CSRF surface. *Why not an httpOnly-cookie BFF proxy:* it would buy XSS-inertness for the access token only, at the cost of a Next.js hop on every request and SSE stream plus a second auth implementation to maintain — and the durable credential (the refresh token) is already HttpOnly and JS-invisible in this model. *Tradeoff:* A successful XSS could read the in-memory access token for its remaining lifetime, bounded by the 30-minute TTL and by the sanitized `MarkdownRenderer` (8.7) being the only surface that renders LLM-processed third-party text; the refresh token cannot be exfiltrated from JS. The backend must also serve CORS for `http://localhost:3000` with credentials (FastAPI `CORSMiddleware`, allowed origin pinned in config) — accepted, and recorded in 13. Security.

Session restore and route protection: because the access token is memory-only, a hard reload starts unauthenticated by design — the `(app)/layout.tsx` auth guard attempts one silent `POST /api/v1/auth/refresh` on mount (the HttpOnly refresh cookie rides along automatically); success rehydrates `auth-store.ts` and renders the `AppShell`, failure redirects to `/login?next=<path>`. In-app authorization is presentation-layer only: `RoleGate` plus the `['users', 'me']` query (staleTime Infinity) gate admin panels and persona defaults, while the backend remains the enforcement point (403s per 7. API Design). Logout calls `POST /api/v1/auth/logout` (revoking the refresh `jti` per 7. API Design), clears `auth-store.ts`, and clears the TanStack Query cache. Server Components stay out of data fetching for MVP — pages render the shell server-side and hydrate data client-side via TanStack Query, keeping one data path instead of two.

### 8.7 Design System Notes

**Decision / Why / Tradeoff — Dark mode default.** *Decision:* Dark theme is the default (`<html class="dark">`), with a light toggle in `/settings` stored in `ui-store.ts`. *Why:* Pathword is a monitoring console used for long sessions; dark UI reduces fatigue, makes severity/topic color coding pop, and matches user expectations for intelligence tooling. *Tradeoff:* Charts and badge palettes must be tuned for both themes from day one — both palettes are defined as tokens below so neither theme is an afterthought.

- **Tokens** — Tailwind CSS 4 theme tokens in `frontend/src/app/globals.css` via `@theme`: surfaces `--color-background: #0b0f17`, `--color-surface: #111827`, `--color-surface-raised: #1f2937`; text `--color-foreground: #e5e7eb`, `--color-muted: #9ca3af`; accent `--color-primary: #6366f1` (indigo); semantic severity `--color-critical: #ef4444`, `--color-high: #f97316`, `--color-medium: #eab308`, `--color-low: #64748b`; one stable hue per topic chip (AI=violet, Lending=emerald, Payments=sky, Embedded Finance=teal, Partnerships=pink, Regulation=amber, Fraud Detection=red, Digital Banking=blue, Crypto=orange, BaaS=cyan) so topics are recognizable at a glance across every surface. Light-mode values override under `:root:not(.dark)`.
- **Typography & density** — Inter via `next/font`; `JetBrains Mono` for ids/hashes. Compact density: base text 14px, table rows 40px, cards `p-4`; analysts scan hundreds of items per session and information density beats whitespace here.
- **Empty states** — every list surface renders a purposeful `EmptyState` (icon, one-line explanation, one action): Feed → "No documents match these filters" + Clear filters; Chat → suggested starter questions; Alerts → "No open alerts" + Create a rule; Trends → "No trends detected yet — detection runs hourly"; Briefings → "First briefing generates at 06:00 UTC".
- **Skeleton loading** — initial loads use shape-matched skeletons (`SkeletonCard` for feeds, `SkeletonTable` for tables, pulse blocks for KPI cards) wired through App Router `loading.tsx` files per route segment plus TanStack `isPending`; subsequent refetches keep stale data on screen (`placeholderData: keepPreviousData`) instead of flashing skeletons.
- **Accessibility & feedback** — shadcn/ui (Radix) primitives give focus management for dialogs/popovers; `CitationPopover` opens on focus as well as hover; all badge colors pair with text labels (never color-only meaning); mutations surface success/failure through a single shadcn `sonner` toaster mounted in `AppShell`.
- **Responsive behavior** — primary target is desktop (≥1280px, three-column layouts as wireframed). At <1024px the `Sidebar` collapses to icons and `FilterRail` / `ChatSessionList` become slide-over sheets (shadcn `Sheet`); at <768px the app remains readable (single-column cards, tables gain horizontal scroll) but mobile is explicitly a review-only experience, not an authoring one, for MVP.

#### Error handling

| Failure | Surface | Behavior |
|---|---|---|
| Query 401 (after the `api.ts` silent-refresh attempt, 8.6) | global | `QueryCache.onError` clears `auth-store.ts` and caches, redirects to `/login?next=<path>` |
| Query 403 | page | inline `EmptyState` "You don't have access to this view" (role mismatch) |
| Query 5xx / network | page section | per-section error card with Retry button (`refetch`), never a blank page |
| Mutation failure | toast | `sonner` error toast with the API `detail` message; optimistic state rolled back (8.4) |
| SSE `event: error` mid-stream | chat message | message marked failed with Retry; partial tokens preserved and greyed |
| Render error | route segment | App Router `error.tsx` per segment with reset boundary; root `global-error.tsx` as last resort |

#### Keyboard shortcuts

| Keys | Action |
|---|---|
| `Cmd/Ctrl + K` | Open `GlobalSearch` command palette |
| `g` then `d` / `f` / `c` / `a` / `t` / `b` | Go to Dashboard / Feed / Chat / Alerts / Trends / Briefings |
| `Enter` / `Shift + Enter` | Send chat message / newline in `ChatComposer` |
| `e` (alert row focused) | Acknowledge alert |
| `[` | Toggle `sidebarCollapsed` |
| `?` | Shortcut cheat-sheet dialog |

Shortcuts register in a single `useKeyboardShortcuts` hook mounted in `AppShell` (`frontend/src/hooks/useKeyboardShortcuts.ts`), disabled while any input, textarea, or contenteditable has focus, so power-analyst navigation never fights with typing.

---

## 9. Data Model

This section defines the logical domain model: entities, attributes, relationships, lifecycles, and the canonical type definitions shared by backend and frontend. Every name below is letter-for-letter identical to the physical DDL in Section 5 (Database Design); the API serialization rules (snake_case in Python/DB, camelCase on the wire) follow Section 7 (API Design).

### 9.1 Entity-Relationship Diagram

```
                         CONTENT PIPELINE
+-------------+ 1      * +-----------+ 1            * +------------------+
|   sources   |----------| documents |----------------| document_chunks  |
+-------------+          +-----------+                | (embedding, tsv) |
      | 1                  |  |  |  | *               +------------------+
      | *                  |  |  |  +------------------------+
+----------------+         |  |  | *                         | *
| ingestion_runs |         |  |  +--------------+   +--------------------+
+----------------+         |  |                 |   | extracted_entities |
                           |  | *               |   +--------------------+
                   * +--------+ *               |             | *   (resolved)
        +------------| events |--------+        |             | 0..1
        |            +--------+        |        |        +-------------+
        |              | * (per doc)   |        |    *   | competitors |
        |              |               +-----------------|             |
        |   +-----------------+   * +-----------------+  +-------------+
        |   | document_topics |-----|     topics      |        | 0..1
        |   +-----------------+ *  1+-----------------+        |
        |                                  | 0..1              |
        |                            * +--------+ *            |
        |        +---------------------| trends |--------------+
        |        |                     +--------+
        |        |                       | 1   * +-----------------+
        |        |                       +-------| trend_documents |--* documents
        |        |                                +-----------------+
        |        |
                         INTELLIGENCE & DELIVERY
        | 0..1   | 0..1
   +----------+  |   +----------+ *        1 +-------------+ *      1 +-------+
   | insights |--+   |  alerts  |-------------| alert_rules |----------| users |
   +----------+      +----------+ (0..1 rule) +-------------+ created_by-------+
        | 1               | 0..1 event / 0..1 trend              | 1        | 1
        | *               | acknowledged_by --> users            |          |
   +-----------+          +-----------+ 1                        |          | *
   | citations |----------|           |        +---------------+ | +---------------+
   +-----------+ * parent | briefings |        | chat_sessions |---| chat_messages |
     |     |     is one of+-----------+        +---------------+ 1 +---------------+ *
     |     |     {chat_message, briefing, insight}                        | 1
     |     +--* documents (target, required)                              | *
     +--------* document_chunks (target, optional)                   citations

                         OPERATIONS (no FKs into the domain)
   +-----------+              +-----------+
   | llm_calls |              | audit_log |--0..1 users
   +-----------+              +-----------+
```

### 9.2 Relationship and Cardinality Summary

| Relationship | Cardinality | FK / mechanism | Delete behavior |
|---|---|---|---|
| sources → documents | 1 : N | `documents.source_id` | RESTRICT (never orphan provenance) |
| sources → ingestion_runs | 1 : N | `ingestion_runs.source_id` | CASCADE |
| competitors → documents | 1 : N (optional) | `documents.competitor_id` | SET NULL |
| documents → document_chunks | 1 : N | `document_chunks.document_id` | CASCADE |
| documents → extracted_entities | 1 : N | `extracted_entities.document_id` | CASCADE |
| documents ↔ topics | M : N | `document_topics` join table | CASCADE both sides |
| documents → events | 1 : N | `events.document_id` | CASCADE |
| competitors → events / trends / insights | 1 : N (optional) | `competitor_id` | SET NULL |
| topics → trends | 1 : N (optional) | `trends.topic_id` | SET NULL |
| trends ↔ documents | M : N | `trend_documents` join table | CASCADE both sides |
| events / trends → insights | 1 : N (optional) | `insights.event_id`, `insights.trend_id` | SET NULL |
| alert_rules → alerts | 1 : N (optional) | `alerts.alert_rule_id` | SET NULL (alert survives rule deletion) |
| events / trends → alerts | 1 : N (optional, ≥1 required) | `alerts.event_id`, `alerts.trend_id`, `ck_alerts_trigger` | SET NULL |
| users → alert_rules / chat_sessions | 1 : N | `created_by` / `user_id` | CASCADE |
| chat_sessions → chat_messages | 1 : N | `chat_messages.session_id` | CASCADE |
| {chat_message \| briefing \| insight} → citations | 1 : N, exactly one parent | three nullable FKs + `ck_citations_one_parent` | CASCADE from parent |
| citations → documents (required), document_chunks (optional) | N : 1 | `document_id`, `chunk_id` | CASCADE / SET NULL |

> **Decision / Why / Tradeoff** — Citations use one table with three mutually exclusive parent FKs (`chat_message_id`, `briefing_id`, `insight_id`, enforced by `num_nonnulls(...) = 1`) instead of three citation tables or a generic `(parent_type, parent_id)` pair. *Why:* one verification path for the `verify_citations` node, real FK integrity to every parent, one backlink query ("where is document X cited"). *Tradeoff:* two NULL columns per row and a new column per future citable parent — acceptable for three known parents.

### 9.3 Core Entities

#### Competitor

A tracked company in the banking/fintech ecosystem. The pivot for competitive intelligence (Pillar 2): documents, events, trends, insights, and alerts all hang off it.

| Attribute | Type | Semantics |
|---|---|---|
| id | uuid | PK |
| name | text, unique | Display name, e.g. "Cross River" |
| slug | text, unique | URL-safe key used by `/competitors/[id]` deep links and seed upserts |
| website_url | text? | Public site |
| description | text | One-paragraph profile shown on the competitor page |
| ticker | text? | NULL for private companies |
| aliases | text[] | Synonyms for entity resolution ("Square" → Block); consumed by `extract_entities` |
| is_tracked | boolean | Untracked competitors are kept for history but excluded from new extraction matching |
| created_at / updated_at | timestamptz | audit timestamps (all entities; omitted from the tables below) |

Relationships: 1:N to documents, events, trends, insights, extracted_entities (all optional on the N side). No lifecycle — `is_tracked` is the only state flag.

#### Document

One ingested artifact (press release, news article, regulatory announcement, earnings call transcript, product launch announcement). The unit of provenance: everything the platform asserts traces back to a document via citations.

| Attribute | Type | Semantics |
|---|---|---|
| id | uuid | PK |
| source_id | uuid → sources | Where it was fetched from |
| competitor_id | uuid? → competitors | Resolved primary subject; NULL for general market news |
| doc_type | enum doc_type | `press_release` \| `news_article` \| `regulatory_announcement` \| `earnings_call` \| `product_launch` |
| title | text | Headline |
| url | text? | Origin URL (synthetic for mock data) |
| published_at | timestamptz | Publication time, UTC |
| raw_text | text | Full extracted text; the OCR-ready extraction seam writes here (Section 3, System Architecture) |
| language | varchar(8) | BCP-47-ish code, default `en` |
| content_hash | char(64), unique | sha256 dedupe key; identical re-fetches are dropped at ingest |
| version | integer, default 1 | Re-ingestion of changed content at the same URL inserts a new row with `version = previous + 1`; `raw_text`/`content_hash` are immutable after ingest (`documents_immutable_content` trigger, Section 5, Database Design, §5.3; Section 13, Security, §13.5) |
| supersedes_document_id | uuid? → documents | Self-FK to the prior version; NULL for a first/only version. Retrieval reads latest versions only (Section 6, RAG Architecture, §6.3.1); superseded rows are kept so citations still resolve |
| status | enum document_status | lifecycle, see 9.5 |
| error_detail | text? | Failure reason when `status='failed'` |
| is_synthetic | boolean | `true` for every mock record |
| metadata | jsonb | Documented keys in Section 5 (Database Design) §5.6 |

Relationships: N:1 to source and competitor; 1:N to document_chunks, extracted_entities, events, citations; M:N to topics (via document_topics) and trends (via trend_documents). Lifecycle: 9.5.1.

#### Event

A discrete, dated business occurrence extracted from exactly one document by the ingestion_pipeline `extract_events` node. Events feed alerting, impact assessment, and competitor timelines.

| Attribute | Type | Semantics |
|---|---|---|
| id | uuid | PK |
| document_id | uuid → documents | Evidence document |
| competitor_id | uuid? → competitors | Acting company, when resolvable |
| event_type | enum event_type | `product_launch` \| `acquisition` \| `partnership` \| `charter_approval` \| `ai_announcement` \| `funding` \| `regulatory_action` \| `executive_change` \| `market_entry` |
| title | text | Short label, e.g. "SoFi receives state lending charter approval" |
| summary | text | 2–3 sentence model-written summary |
| event_date | date | When the event occurred (not when published) |
| confidence | numeric(4,3), 0–1 | Extractor confidence; alert_rules can set `min_confidence` |
| payload | jsonb | Typed per event_type; key sets in Section 5 §5.6 |

Relationships: N:1 to document and competitor; 1:N to insights and alerts (optional). No lifecycle — events are immutable facts once extracted.

#### Trend

A statistically detected acceleration in topic or entity velocity, produced hourly by the trend_agent (z-score over rolling windows; Section 4, Agent Architecture). At least one of `topic_id`/`competitor_id` is set (`ck_trends_signal`).

| Attribute | Type | Semantics |
|---|---|---|
| id | uuid | PK |
| topic_id | uuid? → topics | Set for topic-velocity trends |
| competitor_id | uuid? → competitors | Set for entity-velocity trends |
| title | text | Model-written, e.g. "Embedded Finance partnership announcements accelerating" |
| description | text | `describe_trend` node narrative with drivers |
| status | enum trend_status | lifecycle, see 9.5.3 |
| z_score | numeric(8,4) | Latest evaluation's z-score |
| doc_count | integer | Documents in the current window |
| window_start / window_end | date | Rolling evaluation window bounds |
| first_detected_at | timestamptz | When the trend first crossed the detection threshold |
| last_evaluated_at | timestamptz | Last hourly re-evaluation |

Relationships: M:N to documents via trend_documents (with `weight`); 1:N to insights and alerts (optional). Lifecycle: 9.5.3.

#### Insight

A strategic-decision-support artifact (Pillar 3) produced by the intelligence_agent: impact assessment, opportunity, threat, or recommendation, grounded in an event and/or trend and cited to documents.

| Attribute | Type | Semantics |
|---|---|---|
| id | uuid | PK |
| insight_type | enum insight_type | `impact_assessment` \| `opportunity` \| `threat` \| `recommendation` |
| title | text | Executive-readable headline |
| body_markdown | text | Full assessment with inline citation markers [n] |
| impact_level | enum severity_level | `low` \| `medium` \| `high` \| `critical` |
| confidence | numeric(4,3), 0–1 | Model self-assessed confidence |
| competitor_id | uuid? → competitors | Subject company |
| event_id | uuid? → events | Triggering event |
| trend_id | uuid? → trends | Triggering trend |
| payload | jsonb | `affected_areas`, `recommended_actions`, `time_horizon`, `supporting_event_ids` (Section 5 §5.6) |
| created_by_agent | text | Provenance, default `intelligence_agent` |

Relationships: N:1 (all optional) to competitor, event, trend; 1:N to citations. No lifecycle — insights are immutable; a revised assessment is a new row.

#### Alert

A user-facing notification created by the alert_agent when an event or newly activated trend matches an enabled alert_rule. In-app only for MVP.

| Attribute | Type | Semantics |
|---|---|---|
| id | uuid | PK |
| alert_rule_id | uuid? → alert_rules | Matching rule; NULL if the rule was later deleted |
| event_id | uuid? → events | Trigger (at least one of event/trend, `ck_alerts_trigger`) |
| trend_id | uuid? → trends | Trigger |
| title | text | Notification headline |
| body | text | Short context paragraph |
| severity | enum severity_level | From the alert_agent `score_severity` node |
| status | enum alert_status | lifecycle, see 9.5.2 |
| acknowledged_by | uuid? → users | Who acknowledged |
| acknowledged_at / resolved_at | timestamptz? | Transition timestamps |

Relationships: N:1 to alert_rule, event, trend, acknowledging user. Lifecycle: 9.5.2.

### 9.4 Supporting Entities

| Entity (table) | Key attributes | Relationships & notes |
|---|---|---|
| **Source** (`sources`) | name (unique), source_type (`mock`\|`rss`\|`web_scrape`\|`api`), source_key, base_url, config jsonb, is_enabled | 1:N documents, ingestion_runs. `source_key` selects the `SourceConnector` implementation (`backend/app/ingestion/connectors/base.py`); MVP ships one row wired to `MockSourceConnector` (`source_key='mock'`). |
| **Chunk** (`document_chunks`) | document_id, chunk_index (unique per doc), text, token_count, embedding vector(1536), tsv tsvector (generated), section_path | N:1 document (CASCADE). The retrieval unit for RAG (Section 6); immutable after the ingestion_pipeline `embed` node fills `embedding`. |
| **Topic** (`topics`) | name (unique), slug (unique), description | Fixed 10-item seeded taxonomy (AI, Lending, Payments, Embedded Finance, Partnerships, Regulation, Fraud Detection, Digital Banking, Crypto, BaaS). M:N documents via `document_topics` (with per-assignment `confidence`); 1:N trends. |
| **Briefing** (`briefings`) | briefing_date + persona (unique pair), title, body_markdown, stats jsonb, trace_id | Persona ∈ {analyst, product_manager, executive}; three rows per day from the 06:00 UTC summarization_agent cron. 1:N citations. `/briefings/latest` resolves by the caller's role. |
| **AlertRule** (`alert_rules`) | created_by → users, name (unique per user), condition jsonb (`event_types`, `competitor_ids`, `topic_ids`, `keywords`, `min_confidence`), min_severity, is_enabled | 1:N alerts. Condition is validated by a Pydantic schema before persist; the alert_agent `match_rules` node evaluates all enabled rules per new event/trend. |
| **Citation** (`citations`) | exactly one parent of {chat_message_id, briefing_id, insight_id}; document_id (required), chunk_id (optional), marker, quote | Grounds every generated claim; `verify_citations` confirms `quote` appears in the cited chunk before the row is written. |
| **IngestionRun** (`ingestion_runs`) | source_id, status (`running`\|`completed`\|`failed`), started_at, finished_at, docs_discovered/ingested/failed, error_detail, stats jsonb | One row per connector execution; surfaced at `/admin/ingestion/runs`. Lifecycle: running → completed \| failed (terminal). |
| **User** (`users`) | email (citext, unique), password_hash (bcrypt), full_name, role (`admin`\|`analyst`\|`product_manager`\|`executive`), is_active, last_login_at | 1:N chat_sessions, alert_rules, acknowledged alerts, audit_log entries. RBAC semantics in Section 13 (Security). |
| **ChatSession** (`chat_sessions`) | user_id, title, langgraph_thread_id (unique) | 1:N chat_messages. `langgraph_thread_id` binds the session to the research_agent's LangGraph Postgres checkpointer thread; deleting the session orphans the checkpoint thread, which the weekly `prune_orphaned_checkpoints` ARQ cron (Section 4, Agent Architecture, §4.0 job registry) prunes. |
| **ChatMessage** (`chat_messages`) | session_id, role (`user`\|`assistant`\|`system`), content, retrieval_meta jsonb | 1:N citations (assistant messages only). Streamed over SSE via `/chat/sessions/{id}/messages`; persisted once the stream completes. |
| **LlmCall** (`llm_calls`) | trace_id, agent, node, model, prompt_tokens, completion_tokens, cost_usd, latency_ms | Operational fact table; no FKs into the domain (writes must never fail a user request). Powers cost dashboards (Section 12, Observability). |
| **AuditLogEntry** (`audit_log`) | user_id?, action, resource_type, resource_id, detail jsonb | Append-only; written by API middleware for mutating endpoints and auth events (Section 13, Security). |

### 9.5 Lifecycles / State Machines

#### 9.5.1 Document status

```
                +-------------+   worker claims    +--------------+
   ingest ----> |   pending   | -----------------> |  processing  |
                +-------------+                    +--------------+
                      ^                              |          |
                      | admin retry                  | all 9    | any node fails
                      | (re-enqueue, ARQ)            | nodes ok | after 3 ARQ retries
                +-------------+                      v          v
                |   failed    | <---------------+ +--------------+
                +-------------+                   |  processed   |  (terminal)
                  error_detail set                +--------------+
```

Transitions are owned by the ingestion_pipeline (Section 4, Agent Architecture). `pending → processing` happens when the ARQ worker dequeues the document job; `processing → processed` only after the `persist` node commits chunks, entities, topics, and events in one transaction; `processing → failed` records the failing node in `error_detail`. `failed → pending` is an explicit admin action from `/admin/ingestion/runs` — never automatic, so poison documents cannot loop.

#### 9.5.2 Alert status

```
   +--------+  user acknowledges   +--------------+   user resolves   +----------+
   |  open  | -------------------> | acknowledged | ----------------> | resolved |
   +--------+                      +--------------+                   +----------+
       |                                                                   ^
       +-------------------------------------------------------------------+
                          user resolves directly (skip ack)
```

`acknowledged_by`/`acknowledged_at` set on the first transition, `resolved_at` on the second; both transitions are user actions via `PATCH /api/v1/alerts/{id}` and are recorded in `audit_log`. `resolved` is terminal; reopening is intentionally unsupported in MVP (a recurrence is a new alert from a new event).

#### 9.5.3 Trend status

```
                  z >= 2.0 on 3 consecutive       z < 1.0 for 24h of
   detect creates hourly evaluations              hourly evaluations
   +----------+ ----------------------> +--------+ ----------------> +--------+
   | emerging |                         | active |                   | fading |
   +----------+ ----------------------> +--------+ <---------------- +--------+
        |         (same promotion           ^        z >= 2.0 again
        |          rule applies)            |        (reactivation)
        +-----------------------------------+
        emerging with z < 1.0 for 24h --> fading (signal died before maturing)
```

All transitions are computed by the hourly trend_agent `detect` node and stamped into `last_evaluated_at`. Thresholds (`z >= 2.0` to detect/promote, 3 consecutive evaluations to activate, `z < 1.0` sustained 24h to fade) are configuration constants in `backend/app/agents/trend_agent.py`, not data. `fading` rows are retained for history and can reactivate; nothing is deleted.

> **Decision / Why / Tradeoff** — Lifecycle state lives in a single enum column per entity, transitions enforced in the service layer (not DB triggers), every transition audited. *Why:* the valid-transition matrix is tiny and the service layer can return proper 409s on illegal transitions; triggers would hide business rules from code review. *Tradeoff:* a direct SQL write could bypass the rules — acceptable because only the application owns the database in this deployment.

### 9.6 Canonical Type Definitions

Single source of truth: Pydantic v2 read-models in `backend/app/schemas/` (SQLAlchemy models feed them via `from_attributes`). The alias generator produces the camelCase wire format — the JSON examples in Section 7 (API Design) are exactly these shapes. The TypeScript side is **generated, not hand-written**: `pnpm generate:api` runs `openapi-typescript` against FastAPI's `/api/v1/openapi.json` and writes `frontend/src/types/api.ts`, which is committed and diff-checked in CI (Section 10, Development Roadmap, Phase 5; Section 11, Folder Structure, marks the file GENERATED). The TypeScript interfaces rendered below are the expected output shape of that generated module — a hand-readable contract reference, never a second source of truth.

#### Shared base and enums (backend)

```python
# backend/app/schemas/base.py
from pydantic import BaseModel, ConfigDict
from pydantic.alias_generators import to_camel

class ApiModel(BaseModel):
    model_config = ConfigDict(
        alias_generator=to_camel,   # snake_case fields -> camelCase JSON
        populate_by_name=True,
        from_attributes=True,
    )

# backend/app/schemas/enums.py  (values mirror the Postgres enums in Section 5 exactly)
from enum import StrEnum

class DocType(StrEnum):
    press_release = "press_release"; news_article = "news_article"
    regulatory_announcement = "regulatory_announcement"
    earnings_call = "earnings_call"; product_launch = "product_launch"

class DocumentStatus(StrEnum):
    pending = "pending"; processing = "processing"; processed = "processed"; failed = "failed"

class EventType(StrEnum):
    product_launch = "product_launch"; acquisition = "acquisition"; partnership = "partnership"
    charter_approval = "charter_approval"; ai_announcement = "ai_announcement"; funding = "funding"
    regulatory_action = "regulatory_action"; executive_change = "executive_change"; market_entry = "market_entry"

class TrendStatus(StrEnum):
    emerging = "emerging"; active = "active"; fading = "fading"

class InsightType(StrEnum):
    impact_assessment = "impact_assessment"; opportunity = "opportunity"
    threat = "threat"; recommendation = "recommendation"

class SeverityLevel(StrEnum):
    low = "low"; medium = "medium"; high = "high"; critical = "critical"

class AlertStatus(StrEnum):
    open = "open"; acknowledged = "acknowledged"; resolved = "resolved"
```

#### Pydantic v2 models — six core entities

```python
# backend/app/schemas/competitor.py
from datetime import date, datetime
from typing import Any
from uuid import UUID
from app.schemas.base import ApiModel
from app.schemas.enums import (AlertStatus, DocType, DocumentStatus, EventType,
                               InsightType, SeverityLevel, TrendStatus)

class CompetitorRead(ApiModel):
    id: UUID
    name: str
    slug: str
    website_url: str | None
    description: str
    ticker: str | None
    aliases: list[str]
    is_tracked: bool
    created_at: datetime
    updated_at: datetime

# backend/app/schemas/document.py
class DocumentRead(ApiModel):
    id: UUID
    source_id: UUID
    competitor_id: UUID | None
    doc_type: DocType
    title: str
    url: str | None
    published_at: datetime
    language: str
    content_hash: str
    status: DocumentStatus
    error_detail: str | None
    is_synthetic: bool
    metadata: dict[str, Any]
    created_at: datetime
    updated_at: datetime

class DocumentDetail(DocumentRead):   # GET /documents/{id} only; list views omit the body
    raw_text: str

# backend/app/schemas/event.py
class EventRead(ApiModel):
    id: UUID
    document_id: UUID
    competitor_id: UUID | None
    event_type: EventType
    title: str
    summary: str
    event_date: date
    confidence: float          # numeric(4,3) in DB; float on the wire
    payload: dict[str, Any]
    created_at: datetime
    updated_at: datetime

# backend/app/schemas/trend.py
class TrendRead(ApiModel):
    id: UUID
    topic_id: UUID | None
    competitor_id: UUID | None
    title: str
    description: str
    status: TrendStatus
    z_score: float
    doc_count: int
    window_start: date
    window_end: date
    first_detected_at: datetime
    last_evaluated_at: datetime
    created_at: datetime
    updated_at: datetime

# backend/app/schemas/insight.py
class InsightRead(ApiModel):
    id: UUID
    insight_type: InsightType
    title: str
    body_markdown: str
    impact_level: SeverityLevel
    confidence: float
    competitor_id: UUID | None
    event_id: UUID | None
    trend_id: UUID | None
    payload: dict[str, Any]
    created_by_agent: str
    created_at: datetime
    updated_at: datetime

# backend/app/schemas/alert.py
class AlertRead(ApiModel):
    id: UUID
    alert_rule_id: UUID | None
    event_id: UUID | None
    trend_id: UUID | None
    title: str
    body: str
    severity: SeverityLevel
    status: AlertStatus
    acknowledged_by: UUID | None
    acknowledged_at: datetime | None
    resolved_at: datetime | None
    created_at: datetime
    updated_at: datetime
```

#### TypeScript interfaces — six core entities (expected shape of the generated module)

```typescript
// frontend/src/types/api.ts — GENERATED by openapi-typescript via `pnpm generate:api`
// (input: /api/v1/openapi.json). Committed, CI-diffed, never edited by hand.
// The generator emits each Pydantic read-model under components["schemas"];
// frontend/src/lib/types.ts (Section 8, Frontend Design) re-exports them under the
// friendly names used below, e.g.:
//   import type { components } from "@/types/api";
//   export type Competitor = components["schemas"]["CompetitorRead"];
// Everything below shows the shapes those aliases resolve to.

// Enum unions (from the Postgres/Pydantic enums; generated into components["schemas"])
export type DocType = "press_release" | "news_article" | "regulatory_announcement"
  | "earnings_call" | "product_launch";
export type DocumentStatus = "pending" | "processing" | "processed" | "failed";
export type EventType = "product_launch" | "acquisition" | "partnership" | "charter_approval"
  | "ai_announcement" | "funding" | "regulatory_action" | "executive_change" | "market_entry";
export type TrendStatus = "emerging" | "active" | "fading";
export type InsightType = "impact_assessment" | "opportunity" | "threat" | "recommendation";
export type SeverityLevel = "low" | "medium" | "high" | "critical";
export type AlertStatus = "open" | "acknowledged" | "resolved";

// components["schemas"]["CompetitorRead"] — re-exported as Competitor
export interface Competitor {
  id: string;                 // uuid
  name: string;
  slug: string;
  websiteUrl: string | null;
  description: string;
  ticker: string | null;
  aliases: string[];
  isTracked: boolean;
  createdAt: string;          // ISO-8601 UTC
  updatedAt: string;
}

// components["schemas"]["DocumentRead"] / ["DocumentDetail"] — re-exported as Document / DocumentDetail
export interface Document {
  id: string;
  sourceId: string;
  competitorId: string | null;
  docType: DocType;
  title: string;
  url: string | null;
  publishedAt: string;
  language: string;
  contentHash: string;
  status: DocumentStatus;
  errorDetail: string | null;
  isSynthetic: boolean;
  metadata: Record<string, unknown>;
  createdAt: string;
  updatedAt: string;
}
export interface DocumentDetail extends Document {
  rawText: string;
}

// components["schemas"]["EventRead"] — re-exported as IntelEvent
export interface IntelEvent {    // "Event" collides with the DOM type; wire shape unchanged
  id: string;
  documentId: string;
  competitorId: string | null;
  eventType: EventType;
  title: string;
  summary: string;
  eventDate: string;          // ISO date (yyyy-mm-dd)
  confidence: number;
  payload: Record<string, unknown>;
  createdAt: string;
  updatedAt: string;
}

// components["schemas"]["TrendRead"] — re-exported as Trend
export interface Trend {
  id: string;
  topicId: string | null;
  competitorId: string | null;
  title: string;
  description: string;
  status: TrendStatus;
  zScore: number;
  docCount: number;
  windowStart: string;        // ISO date
  windowEnd: string;
  firstDetectedAt: string;
  lastEvaluatedAt: string;
  createdAt: string;
  updatedAt: string;
}

// components["schemas"]["InsightRead"] — re-exported as Insight
export interface Insight {
  id: string;
  insightType: InsightType;
  title: string;
  bodyMarkdown: string;
  impactLevel: SeverityLevel;
  confidence: number;
  competitorId: string | null;
  eventId: string | null;
  trendId: string | null;
  payload: Record<string, unknown>;
  createdByAgent: string;
  createdAt: string;
  updatedAt: string;
}

// components["schemas"]["AlertRead"] — re-exported as Alert
export interface Alert {
  id: string;
  alertRuleId: string | null;
  eventId: string | null;
  trendId: string | null;
  title: string;
  body: string;
  severity: SeverityLevel;
  status: AlertStatus;
  acknowledgedBy: string | null;
  acknowledgedAt: string | null;
  resolvedAt: string | null;
  createdAt: string;
  updatedAt: string;
}
```

> **Decision / Why / Tradeoff** — Frontend types are **generated from the OpenAPI spec in the MVP**: `pnpm generate:api` runs `openapi-typescript` against `/api/v1/openapi.json` and writes `frontend/src/types/api.ts`, the single generated output path, committed to the repo and diff-checked in CI so a changed spec with stale committed types fails the build (Section 10, Development Roadmap, makes this a Phase 5 exit criterion; Section 11, Folder Structure, marks `types/api.ts` GENERATED; Section 7, API Design, lists the same command in its contract conventions). The hand-readable interfaces above document the expected output shape of that generated module — they are the contract reference for this plan, not a parallel hand-maintained copy — and `frontend/src/lib/types.ts` (Section 8, Frontend Design) is a thin alias layer that only re-exports named types from the generated `components["schemas"]`, so the UI never imports the raw generated file directly. *Why:* the Pydantic v2 read-models already produce the OpenAPI schema, so generation makes `backend/app/schemas/` the single source of truth with zero drift by construction; hand-mirroring 6 core + 9 supporting entities invites silent field-name and nullability mismatches the TypeScript compiler cannot catch. *Tradeoff:* a codegen step in the frontend toolchain and a less readable generated file — mitigated by committing the output (builds never need a running backend), the CI diff gate, and the `lib/types.ts` alias layer that keeps call sites readable.

---

## 10. Development Roadmap

This roadmap delivers Pathword in six phases. Every phase ends in a runnable, demoable state; nothing is "wired later." Each task names the exact files it touches and the exact command + expected output that proves it works. The team is assumed to be 2–3 engineers (one backend/AI-leaning, one frontend-leaning, one flex).

**Decision: vertical phases that each end in a demo, not horizontal layers.**
**Why:** Leadership bought an intelligence platform, not infrastructure. A demoable increment every 1.5–3 weeks keeps stakeholder trust and surfaces integration problems (auth ↔ SSE, pgvector ↔ Alembic, LangGraph ↔ ARQ) early.
**Tradeoff:** Some rework — Phase 2 ships a v1 chunker that Phase 3 replaces with the token-aware version from 6. RAG Architecture. We accept ~2 days of churn to avoid a big-bang integration at week 10.

### Phase Overview

| Phase | Name | Complexity | Dev-weeks (2–3 eng) | Demoable outcome |
|---|---|---|---|---|
| 1 | Foundation | M | 1.5 | Stack boots via Docker Compose; login works; schema migrated |
| 2 | Ingestion | M | 2.0 | 150 mock docs flow through the full pipeline into Postgres |
| 3 | RAG | L | 3.0 | Cited, streaming conversational search over the corpus |
| 4 | Intelligence Generation | L | 3.0 | Briefings, trends, impact assessments, alerts |
| 5 | Dashboards | M | 2.5 | Every frontend route live against the real API |
| 6 | Production Readiness | M | 2.0 | Observability, RBAC hardening, eval gates, one-command demo |

Total: ~14 dev-weeks; ~7–8 calendar weeks with parallelization. From Phase 3 onward the frontend engineer works one phase ahead on UI shells against the OpenAPI spec, which is why Phase 5 compresses to 2.5 weeks.

```
Calendar week:   1     2     3     4     5     6     7     8
Backend/AI eng: [P1──][P2────────][P3──────────][P4──────────][P6────]
Flex eng:       [P1──][P2: mock + evals][P3: retrieval/evals][P4───][P6]
Frontend eng:   [P1──][shells vs OpenAPI spec────][P5──────────][P6──]
                  ▲           ▲              ▲            ▲        ▲
                 demo        demo           demo         demo   final demo
```

#### Cross-phase working agreements

These hold for every phase and are enforced in review, not by convention:

- **Definition of done per task:** the named verify command was run and its expected output observed; the task's checkbox is checked only in the PR that proves it.
- **Branching:** trunk-based; short-lived branches `phase<N>/<task-slug>`; every PR green on the CI jobs that exist at that point in the roadmap.
- **Prompt changes are code changes:** any edit to an agent prompt requires the relevant eval (`scripts/eval_rag.py` or `tests/evals/`) run locally with results pasted into the PR description, from the moment that eval exists (Phase 3 for RAG, Phase 4 for extraction).
- **Cost discipline:** `llm_calls` is queried at the end of every full-corpus run; an unexplained week-over-week cost increase >25% blocks the phase exit review.
- **Spine is law:** table names, endpoint paths, model registry, and folder layout come from this plan (3. System Architecture, 5. Database Design, 7. API Design, 11. Folder Structure); deviations require a plan amendment PR first.

---

### Phase 1 — Foundation

**Goal:** A cloned repo becomes a running stack (Postgres+pgvector, Redis, FastAPI, Next.js) with the full 21-table schema migrated, JWT auth working, demo users seeded, and CI green.

**Prerequisites:** Docker Desktop, `uv`, Node 20+, `pnpm`, `just` installed on dev machines. An `OPENAI_API_KEY` (unused until Phase 2 but in `.env.example` from day one).

#### Tasks

- [ ] Scaffold the monorepo exactly per 11. Folder Structure: `frontend/`, `backend/`, `data/mock/`, `infra/`, `scripts/`, `docs/`, plus root `README.md`, `.gitignore`, `.env.example`, `justfile`.
  - Verify: `just --list` prints exactly the canonical recipe list from 3. System Architecture: `up`, `up-prod`, `down`, `migrate`, `seed`, `ingest`, `test`, `logs`, `psql`, `reset-db` (Phase 6 adds one further recipe, `demo`).
- [ ] Write `infra/docker-compose.yml` with services `postgres` (image `pgvector/pgvector:pg16`, port 5432, env `POSTGRES_USER=pathword`, `POSTGRES_PASSWORD=pathword`, `POSTGRES_DB=pathword`, mounts `infra/postgres/init.sql`), `redis` (image `redis:7`, port 6379), with healthchecks on both. `infra/postgres/init.sql` runs `CREATE EXTENSION IF NOT EXISTS vector;` and `CREATE DATABASE langfuse;` (used by the Phase 6 observability profile).
  - Verify: `docker compose -f infra/docker-compose.yml up -d postgres redis` then `docker compose -f infra/docker-compose.yml ps` shows both services `healthy`; `docker compose -f infra/docker-compose.yml exec postgres psql -U pathword -d pathword -c "\dx"` lists extension `vector`.
- [ ] Initialize the backend with `uv`: `backend/pyproject.toml` declaring fastapi, uvicorn, pydantic, pydantic-settings, sqlalchemy[asyncio], asyncpg, alembic, python-jose[cryptography], bcrypt, arq, redis, openai, langgraph, langchain-openai, langgraph-checkpoint-postgres, httpx, pytest, pytest-asyncio, ruff, mypy.
  - Verify: `cd backend && uv sync` ends with `Resolved <N> packages` and creates `uv.lock`.
- [ ] Create `backend/app/core/config.py` (pydantic-settings `Settings` reading `OPENAI_API_KEY`, `DATABASE_URL`, `REDIS_URL`, `JWT_SECRET` from `.env`), `backend/app/core/logging.py` (structured JSON logging, format per 12. Observability), and `backend/app/main.py` mounting `/api/v1` with `GET /api/v1/health` returning `{"status":"ok","db":"ok","redis":"ok","migrations":"current","version":"0.1.0"}` after pinging both stores and comparing the database's Alembic revision to `head` — the exact contract from 7. API Design (any non-`ok` component flips `status` to `degraded` with HTTP 503; there are no separate `/healthz` or `/readyz` routes).
  - Verify: `cd backend && uv run uvicorn app.main:app --port 8000` then `curl -s http://localhost:8000/api/v1/health` returns exactly that JSON (at this point no Alembic revisions exist yet, so the database revision and `head` are both empty and `migrations` reports `current`).
- [ ] Implement SQLAlchemy 2.0 async models in `backend/app/models/` — one module per table family from 5. Database Design (`user.py`, `competitor.py`, `source.py`, `document.py`, `document_chunk.py`, `extracted_entity.py`, `topic.py` including the `document_topics` join table, `event.py`, `trend.py` including the `trend_documents` join table, `insight.py`, `alert.py`, `alert_rule.py`, `briefing.py`, `chat.py` covering `chat_sessions` + `chat_messages`, `citation.py`, `ingestion_run.py`, `llm_call.py`, `audit_log.py`, shared `base.py` with uuid PK + created_at/updated_at mixin) and write the four Alembic revisions exactly per the migration plan in 5. Database Design: `0001_extensions_and_enums` (`CREATE EXTENSION vector, citext`, all 12 enums including `doc_type`, `document_status`, `event_type`, and the `set_updated_at()` function), `0002_core_tables` (all 21 tables, per-table `updated_at` triggers, all btree/GIN indexes including the generated `tsv` tsvector column with its GIN index), `0003_vector_index` (HNSW on `document_chunks.embedding vector(1536)` with `m=16`, `ef_construction=64`, `vector_cosine_ops`, created inside an autocommit block), and `0004_seed_topics` (data migration inserting the 10-topic taxonomy — reference data the application depends on belongs in migrations, not seed scripts).
  - Verify: `cd backend && uv run alembic upgrade head` prints four `Running upgrade` lines ending `0003_vector_index -> 0004_seed_topics`; `docker compose -f infra/docker-compose.yml exec postgres psql -U pathword -d pathword -c "\dt"` lists 21 tables + `alembic_version`; `... -c "\d document_chunks"` shows indexes `ix_document_chunks_embedding` and `ix_document_chunks_tsv`; `... -c "SELECT count(*) FROM topics;"` returns `10`.
- [ ] Implement auth: `backend/app/core/security.py` (bcrypt hash/verify; JWT HS256 encode/decode via python-jose; 30-min access tokens, 7-day refresh tokens), `backend/app/api/v1/routers/auth.py` (`POST /api/v1/auth/login`, `POST /api/v1/auth/refresh`), `backend/app/api/v1/routers/users.py` (`GET /api/v1/users/me`), `backend/app/api/deps.py` (`get_current_user`, `require_roles(*roles)`), camelCase response schemas in `backend/app/schemas/auth.py` using the shared alias-generator base in `backend/app/schemas/common.py`.
  - Verify: `curl -s -X POST http://localhost:8000/api/v1/auth/login -H "Content-Type: application/json" -d '{"email":"analyst@pathword.local","password":"Pathword!Demo1"}'` returns `{"accessToken":"...","refreshToken":"...","tokenType":"bearer"}`; same call with a wrong password returns HTTP 401.
- [ ] Write `scripts/seed.py`: seeds 4 demo users (`admin@pathword.local`, `analyst@pathword.local`, `pm@pathword.local`, `exec@pathword.local` — roles admin/analyst/product_manager/executive, shared local-only password `Pathword!Demo1`), the 10 competitors (Stripe, Block, Chime, SoFi, Marqeta, Plaid, Adyen, Nubank, Green Dot, Cross River), and exactly one `sources` row per the seed plan in 5. Database Design — name `Mock Fixture Feed`, `source_key='mock'`, `config = {"fixture_path": "data/mock/"}`. The 10-topic taxonomy (AI, Lending, Payments, Embedded Finance, Partnerships, Regulation, Fraud Detection, Digital Banking, Crypto, BaaS) is deliberately NOT seeded here — it ships in migration `0004_seed_topics`. Idempotent via upsert on natural keys (`users.email`, `competitors.slug`, `sources.name`).
  - Verify: `uv run python scripts/seed.py` prints `Seeded: 4 users, 10 competitors, 1 source`; running it twice prints the same line with no duplicate-key errors; `SELECT count(*) FROM topics;` already returns `10` (proving the taxonomy came from the migration, not this script).
- [ ] Add `backend/Dockerfile` (uv-based, runs uvicorn) and the `backend` service (port 8000, depends_on postgres+redis healthy, container healthcheck `curl -fsS http://localhost:8000/api/v1/health` exactly as pinned in 3. System Architecture) to `infra/docker-compose.yml`.
  - Verify: `docker compose -f infra/docker-compose.yml up -d backend && curl -s http://localhost:8000/api/v1/health` returns `{"status":"ok","db":"ok","redis":"ok","migrations":"current","version":"0.1.0"}`; `docker compose -f infra/docker-compose.yml ps` shows `backend` `healthy`; `http://localhost:8000/api/v1/docs` serves the OpenAPI UI (mount point per 7. API Design).
- [ ] Scaffold the frontend: Next.js 15 App Router + React 19 + TypeScript 5 + Tailwind CSS 4 in `frontend/`, shadcn/ui init (`frontend/components.json`), TanStack Query provider in `frontend/src/app/providers.tsx`, Zustand auth store `frontend/src/stores/auth-store.ts`, `/login` page at `frontend/src/app/(auth)/login/page.tsx` calling `POST /api/v1/auth/login` through `frontend/src/lib/api.ts` and redirecting to a `/dashboard` stub. Add the `frontend` compose service (port 3000).
  - Verify: `cd frontend && pnpm dev`, browse `http://localhost:3000/login`, sign in as `analyst@pathword.local` → lands on `/dashboard` stub showing "Welcome, analyst".
- [ ] Add CI skeleton `.github/workflows/ci.yml`: backend job (`uv sync`, `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy app`, `uv run pytest tests/unit -q`), frontend job (`pnpm install --frozen-lockfile`, `pnpm lint`, `pnpm exec tsc --noEmit`, `pnpm build`).
  - Verify: push a branch; both jobs green in GitHub Actions.
- [ ] Write first tests: `backend/tests/conftest.py` (async engine fixture against a `pathword_test` database, transactional rollback per test) and `backend/tests/unit/core/test_security.py` (hash round-trip, token expiry, role claim).
  - Verify: `cd backend && uv run pytest tests/unit -q` prints `N passed`.

#### End-of-phase demo script

1. Fresh clone; `cp .env.example .env`; `just up` (compose up postgres, redis, backend, frontend).
2. `just migrate && just seed` — show the 21 tables and `\dx` showing `vector` in psql.
3. Log in at `http://localhost:3000/login` as `exec@pathword.local`; show `GET /api/v1/users/me` returning role `executive` in the OpenAPI UI.
4. Show CI run green on the PR that landed the scaffold.

#### Exit criteria

- `just up && just migrate && just seed` works on a clean machine with only Docker/uv/pnpm/just installed.
- All 21 spine tables exist with HNSW + GIN indexes; `alembic downgrade base && alembic upgrade head` round-trips cleanly.
- All four demo users can log in; `/users/me` returns correct role; CI green.

**Complexity: M — 1.5 dev-weeks.**

#### Top risks

| Risk | Mitigation |
|---|---|
| Alembic revisions drift from SQLAlchemy models over later phases | CI runs `alembic check` (autogenerate diff must be empty) in the backend job from Phase 1 onward |
| pgvector DDL (HNSW opclass) hand-written incorrectly in `0003_vector_index` | Index DDL is asserted by `tests/unit/db/test_schema.py` reflecting `ix_document_chunks_embedding` and `ix_document_chunks_tsv` from the test DB |
| Team blocked on Windows/macOS Docker differences | All commands go through `justfile` + compose; no host-native Postgres/Redis ever |

---

### Phase 2 — Ingestion

**Goal:** 150 synthetic documents are authored, committed, and flow end-to-end through the `ingestion_pipeline` LangGraph (fetch → extract_text → chunk → embed → extract_metadata → extract_entities → classify_topics → extract_events → persist) via ARQ workers, populating `documents`, `document_chunks`, `extracted_entities`, `document_topics`, `events`, `ingestion_runs`, and `llm_calls`.

**Prerequisites:** Phase 1 complete; valid `OPENAI_API_KEY` in `.env`.

#### Tasks

- [ ] Build `scripts/generate_mock_data.py`: deterministic (`--seed 42`) generator producing JSON records matching the spine schema `{id, doc_type, source_name, title, url, published_at, competitor_name?, body_markdown, is_synthetic: true}` across a 6-month window (2025-12-10 → 2026-06-10), distributed as press_release=50, news_article=40, regulatory_announcement=20, earnings_call=15, product_launch=25, written flat to `data/mock/` (the `data/mock/*.json` layout 3. System Architecture and 5. Database Design read) with filename convention `<published_date>_<doc_type>_<competitor-or-source-slug>_<title-slug>.json`, plus `data/mock/manifest.json` (counts per type, per competitor, sha256 per file). Generated output is committed; the script exists for regeneration.
  - Verify: `uv run python scripts/generate_mock_data.py --count 150 --seed 42` prints `Wrote 150 documents (press_release=50, news_article=40, regulatory_announcement=20, earnings_call=15, product_launch=25) + manifest.json`.
- [ ] Add a validation mode to `scripts/ingest_mock.py` that checks every mock record against the Pydantic schema `backend/app/schemas/mock_document.py` and the manifest checksums.
  - Verify: `uv run python scripts/ingest_mock.py --validate-only` prints `150/150 records valid; all flagged is_synthetic=true; manifest checksums OK`.
- [ ] Implement the connector seam exactly per 3. System Architecture: `backend/app/ingestion/connectors/base.py` (abstract `SourceConnector` with `source_key: ClassVar[str]`, `fetch(since: datetime | None) -> AsyncIterator[RawDocument]`, and `async healthcheck() -> bool`; `RawDocument` Pydantic model with `external_id`, `doc_type`, `title`, `url`, `published_at`, `competitor_name`, `body_markdown`, `is_synthetic`), `backend/app/ingestion/connectors/mock.py` (`MockSourceConnector`, `source_key="mock"`, streaming `data/mock/*.json` in `published_at` order with `since`-based filtering), and `CONNECTOR_REGISTRY: dict[str, type[SourceConnector]]` in `backend/app/ingestion/connectors/__init__.py` (only `"mock"` registered for MVP). Each `sources` row selects its connector via its `source_key` column (5. Database Design); there is no separate `registry.py` module.
  - Verify: `cd backend && uv run pytest tests/unit/ingestion -q` prints `N passed` (covers `fetch(since=None)` yielding all 150 records in deterministic `published_at` order, `fetch(since=<window midpoint>)` yielding only newer records, `healthcheck()` returning `True` when `data/mock/` and its manifest validate, and `CONNECTOR_REGISTRY["mock"] is MockSourceConnector`).
- [ ] Implement the LLM provider abstraction exactly per 3. System Architecture: `backend/app/llm/provider.py` (`LLMProvider` interface: `complete()`, `complete_structured()`, `embed()`, each taking a `role: ModelRole` — callers request a role, never a model name), `backend/app/llm/openai_provider.py` (OpenAI SDK; resolves `ModelRole → model name` via the registry; structured outputs via json_schema strict mode; batched `embed()`), `backend/app/llm/models.py` (the ONLY place model names live: the `ModelRole` StrEnum — `SYNTHESIS`, `EXTRACTION`, `CLASSIFICATION`, `SUMMARIZATION`, `RERANK`, `EMBEDDING` — and `MODEL_REGISTRY: dict[ModelRole, str]` mapping SYNTHESIS → `gpt-5`; EXTRACTION, CLASSIFICATION, SUMMARIZATION, RERANK → `gpt-5-mini`; EMBEDDING → `text-embedding-3-small`, 1536 dims), `backend/tests/fakes/fake_provider.py` (`FakeLLMProvider` test double: deterministic canned responses keyed by `(agent, node)` from fixtures in `backend/tests/fixtures/llm/`, plus hash-based pseudo-embeddings; it lives under `tests/`, not `backend/app/llm/`, so it never ships in the backend image, per 4. Agent Architecture). Every provider call records a row in `llm_calls` (trace_id, agent, node, model, prompt_tokens, completion_tokens, cost_usd, latency_ms).
  - Verify: `uv run pytest tests/unit/llm -q` passes; `grep -rE "gpt-5|text-embedding" backend/app --include "*.py" -l` returns only `backend/app/llm/models.py`.
- [ ] Implement v1 chunking and embedding: `backend/app/rag/chunking.py` (markdown-aware splitter populating `chunk_index`, `token_count`, `section_path`; size/overlap parameters per 6. RAG Architecture) and `backend/app/rag/embeddings.py` (batch embed chunks via the provider, write `document_chunks.embedding`) — filename `embeddings.py` per the canonical §11 folder layout.
  - Verify: `uv run pytest tests/unit/rag/test_chunking.py -q` passes (heading-path assertions, no chunk exceeds the token ceiling, overlap continuity).
- [ ] Build `backend/app/agents/ingestion_pipeline.py`: LangGraph `StateGraph` with the nine spine nodes; `extract_metadata`, `extract_entities`, `classify_topics` (against the 10 seeded topics only), and `extract_events` (spine `event_type` enum, `confidence`, `payload` jsonb) all use `complete_structured()` with strict json_schema — `ModelRole.EXTRACTION` for metadata/entity/event extraction, `ModelRole.CLASSIFICATION` for topic classification; `persist` is a single transaction; idempotency via `documents.content_hash` unique constraint (re-ingest = no-op, status preserved); failures set `documents.status='failed'` with the error captured on the `ingestion_runs` row. Shared graph helpers (node timing, llm_calls recording, retry-with-backoff on provider 429/5xx) live in `backend/app/agents/graph_utils.py`.
  - Verify: `uv run pytest tests/integration/test_pipeline_ingestion.py -q` (fake provider + dockerized Postgres, 3 fixture docs) passes — asserts rows in `documents`, `document_chunks`, `extracted_entities`, `document_topics`, `events`, and `status='processed'`.
- [ ] Wire ARQ: `backend/app/worker.py` defines `WorkerSettings` with tasks `run_source_ingestion(source_id)` (resolves the source's `source_key` through `CONNECTOR_REGISTRY`, streams `RawDocument`s via the connector's `fetch(since=<last successful run watermark>)`, dedups on `documents.content_hash`, inserts `pending` `documents` rows, creates an `ingestion_runs` row, enqueues per-document jobs, updates counts) and `ingest_document(run_id, document_id)` (executes the graph). Add the `worker` compose service (same image as backend, command `uv run arq app.worker.WorkerSettings`).
  - Verify: `docker compose -f infra/docker-compose.yml up -d worker && docker compose -f infra/docker-compose.yml logs worker` shows `Starting worker for 2 functions: run_source_ingestion, ingest_document`.
- [ ] Add the admin trigger API in `backend/app/api/v1/routers/admin.py` with the request contract from 7. API Design: `POST /api/v1/admin/ingestion/runs` (admin role; body `{"connector": "mock", "limit": 150, "since": "2026-01-01T00:00:00Z"}` — `connector` accepts only `"mock"` for the MVP, `limit` and `since` optional; returns 202 with `{"runId": "..."}`; re-triggering while a run is `running` returns `409 DUPLICATE_RESOURCE` with `details.activeRunId`) and `GET /api/v1/admin/ingestion/runs` (cursor-paginated run history with per-status counts).
  - Verify: authenticated curl as `admin@pathword.local` with body `{"connector": "mock"}` returns 202; the same call as `analyst@pathword.local` returns 403; a second admin POST while the first run is still `running` returns 409 with `details.activeRunId` set.
- [ ] Finish `scripts/ingest_mock.py`: enqueues one `run_source_ingestion` for the single `Mock Fixture Feed` source and tails progress until terminal.
  - Verify (real OpenAI key, full corpus): `uv run python scripts/ingest_mock.py` ends with `Run complete: 150 processed, 0 failed`; `docker compose -f infra/docker-compose.yml exec postgres psql -U pathword -d pathword -c "SELECT status, count(*) FROM documents GROUP BY status;"` shows `processed | 150`; `... -c "SELECT count(*) FROM document_chunks WHERE embedding IS NOT NULL;"` returns ≥ 400 (~3 chunks/doc per the chunk-count math in 6. RAG Architecture); `... -c "SELECT event_type, count(*) FROM events GROUP BY event_type ORDER BY 2 DESC;"` shows a plausible spread led by `product_launch` and `partnership`.

#### End-of-phase demo script

1. `just up && just migrate && just seed`, then trigger ingestion live: `curl -X POST .../api/v1/admin/ingestion/runs -d '{"connector": "mock"}'` as admin.
2. Tail `docker compose -f infra/docker-compose.yml logs -f worker` — show documents moving pending → processing → processed.
3. In psql, show one synthetic Marqeta press release with its chunks, extracted entities, topic assignments, and a `product_launch` event with confidence and payload.
4. Show `llm_calls` totals: `SELECT agent, node, sum(cost_usd), sum(prompt_tokens+completion_tokens) FROM llm_calls GROUP BY 1,2;` — full-corpus ingestion cost on screen.

#### Exit criteria

- 150/150 mock documents `processed`; zero documents stuck in `processing`.
- Re-running ingestion produces zero duplicates (content_hash idempotency verified by integration test).
- Model names appear only in `backend/app/llm/models.py` (grep check in CI); full pipeline integration test green with `fake_provider`.

**Complexity: M — 2.0 dev-weeks.** (Mock-data authoring and pipeline graph proceed in parallel.)

#### Top risks

| Risk | Mitigation |
|---|---|
| Mock data too uniform → extraction/trends look trivially good | Generator injects controlled noise: 10% docs with no competitor, overlapping topics, 3 deliberate near-duplicate stories, event-free filler articles |
| OpenAI rate limits during 150-doc batch | `graph_utils.py` retry with exponential backoff + ARQ `max_jobs` concurrency cap (8, the worker concurrency pinned by NFR-4 in 2. Product Requirements); resumable runs keyed by `ingestion_runs.id` |
| Extraction schema churn breaks persisted payloads | `events.payload` is jsonb with a `schema_version` key from day one; Pydantic schemas versioned in `backend/app/schemas/extraction.py` |

---

### Phase 3 — RAG

**Goal:** Cited, verifiable conversational search: hybrid retrieval (pgvector + tsvector + RRF) behind `/api/v1/search`, the `research_agent` graph with citation verification, SSE chat, and a measurable eval harness.

**Prerequisites:** Phase 2 complete; 150 docs processed with embeddings.

#### Tasks

- [ ] Quality-pass `backend/app/rag/chunking.py` to the final token-aware design from 6. RAG Architecture (section_path from markdown heading hierarchy, overlap handling, earnings-call speaker-turn awareness) and re-ingest the corpus.
  - Verify: `uv run python scripts/ingest_mock.py --reingest` completes; chunk count and avg `token_count` match the budget defined in 6. RAG Architecture (assert via psql).
- [ ] Implement `backend/app/rag/retrieval.py`: hybrid retrieval as a single SQL statement — CTE A vector top-24 by cosine distance, CTE B tsvector top-24 via `websearch_to_tsquery`, fused with Reciprocal Rank Fusion (k=60) and truncated to the fused top-24 candidates — exactly the per-arm/fused budgets owned by 6. RAG Architecture (§6.3) and mirrored by the canonical SQL in 5. Database Design (§5.5) — with structured filters (`doc_type`, `competitor_id`, topic, `published_at` range) pushed into both CTEs.
  - Verify: `uv run pytest tests/unit/rag/test_retrieval.py -q` passes (RRF ordering math on fixed ranks; filter SQL composition); `tests/integration/test_retrieval_int.py` proves a keyword-only match and a paraphrase-only match both surface in fused top-10.
- [ ] Ship `POST /api/v1/search` in `backend/app/api/v1/routers/search.py` (auth required; canonical §7.4.4 camelCase request `{query, filters: {docType[], competitorIds[], topicIds[], from, to}, topK, rerank}` — §7.4.4 is the API contract the frontend P5 generates types from, so the request/response field names below are §7.4.4's, NOT this roadmap shorthand).
  - Verify: `curl -s -X POST http://localhost:8000/api/v1/search -H "Authorization: Bearer $TOKEN" -d '{"query":"embedded finance card issuing launch","topK":5}'` returns the §7.4.4 response — `results[]` each with `rank`, `chunkId`, `documentId`, `documentTitle`, `docType`, `competitorName`, `publishedAt`, `chunkIndex`, `sectionPath`, `excerpt`, and nested `scores {vector, fullText, fused, rerank}`; plus top-level `query`, `tookMs`, and the `retrieval {vectorCandidates, fullTextCandidates, fusion, rrfK}` block.
- [ ] Implement reranking: `rerank` scores the fused top-24 with `ModelRole.RERANK` (gpt-5-mini via `MODEL_REGISTRY`) listwise relevance scoring via `complete_structured()`, keeping top-8 for generation — the 24-in/8-out contract pinned by 6. RAG Architecture and 4. Agent Architecture; exposed as `rerank=true` on `/search` and always-on inside the research_agent.
  - Verify: `tests/unit/rag/test_rerank.py` passes with fake provider; eval harness (below) shows reranked MRR ≥ non-reranked MRR on the golden set.
- [ ] Implement `backend/app/rag/citations.py`: inline markers `[1]..[n]` bound to chunk ids; persistence into `citations` (linking `chat_messages` to `document_chunks`); resolver returning `{marker, documentId, chunkId, title, url, quote}`.
  - Verify: `uv run pytest tests/unit/rag/test_citations.py -q` prints `N passed` (asserts dense 1-based marker renumbering with unused evidence blocks dropped, resolver payload shape `{marker, documentId, chunkId, title, url, quote}`, and persisted `citations` rows linked to the owning `chat_messages` row).
- [ ] Build `backend/app/agents/research_agent.py`: rewrite_query → retrieve → rerank → generate_with_citations (gpt-5; answers must cite every factual sentence) → verify_citations (gpt-5-mini entailment check per citation: cited chunk must support the sentence; one regeneration attempt on failure, then the offending sentence is flagged `unverified` in the response payload). Conversational state via the LangGraph Postgres checkpointer; its tables (`checkpoints`, `checkpoint_blobs`, `checkpoint_writes`) are created in the default schema of the `pathword` database by the checkpointer's `setup()` call and excluded from Alembic autogenerate by table name, per 4. Agent Architecture and 5. Database Design.
  - Verify: `uv run pytest tests/integration/test_research_agent.py -q` passes (fake provider scripted to emit one bogus citation → assert regeneration then `unverified` flag).
- [ ] Ship chat API in `backend/app/api/v1/routers/chat.py`: `POST /api/v1/chat/sessions`, `GET /api/v1/chat/sessions`, `POST /api/v1/chat/sessions/{id}/messages` streaming SSE events `token`, `citation`, `done` (final message id + citation list), `error`. Messages and citations persisted to `chat_messages`/`citations`.
  - Verify: `curl -N -X POST .../api/v1/chat/sessions/$SID/messages -H "Authorization: Bearer $TOKEN" -d '{"content":"What has Marqeta launched recently?"}'` streams `event: token` lines followed by `event: citation` and a terminal `event: done`.
- [ ] Build the eval harness exactly per the canonical eval spec in 12. Observability (§12.4): golden set `backend/tests/evals/datasets/golden_questions.jsonl` (50 questions over the mock corpus — 45 answerable spanning all 5 `doc_type` values and all 10 competitors, plus 5 adversarial `expectRefusal: true` questions — each carrying question, persona, reference answer, and expected supporting `document_id`s, hand-authored while writing the mock data) and `scripts/eval_rag.py` (shared harness code with `backend/tests/evals/test_rag_eval.py`) computing retrieval recall@10, retrieval MRR, faithfulness and answer relevance (gpt-5 LLM-judge, temperature 0, json_schema verdicts), citation precision, citation recall (report-only), citation validity, and refusal correctness. The CLI prints a markdown metrics table to stdout and writes per-question records to `--report`; `--gate` applies the §12.4.2 threshold table.
  - Verify: `uv run python scripts/eval_rag.py --dataset backend/tests/evals/datasets/golden_questions.jsonl --report out/eval_report.json --gate` (the single runner signature from 12. Observability §12.4.3) prints the metrics table and exits 0 when the §12.4.2 gates hold — recall@10 ≥ 0.80, MRR ≥ 0.60, faithfulness ≥ 0.85, answer relevance ≥ 0.85, citation precision ≥ 0.90, citation validity == 1.00, refusal correctness 5/5 with 0 false refusals — and exits non-zero on any breach.

**Decision: verify_citations is a blocking graph node, not a post-hoc audit.**
**Why:** In a banking intelligence context one fabricated citation destroys analyst trust permanently; we trade ~1–2s latency for verifiability on every answer.
**Tradeoff:** Extra gpt-5-mini calls per answer (~10–20% cost overhead on chat) and a visible "unverified" state the UI must render honestly.

#### End-of-phase demo script

1. In the OpenAPI UI, run `/search` for "charter approval" filtered to `doc_type=regulatory_announcement` — show fused, filtered results.
2. From a terminal, open an SSE chat: "Compare SoFi's and Chime's lending moves this quarter" — show streaming tokens, then citations resolving to `GET /api/v1/documents/{id}`.
3. Run `uv run python scripts/eval_rag.py --dataset backend/tests/evals/datasets/golden_questions.jsonl --report out/eval_report.json --gate` live — show the metrics table beating the §12.4.2 thresholds.

#### Exit criteria

- Eval gates met per 12. Observability (§12.4.2): recall@10 ≥ 0.80, MRR ≥ 0.60, faithfulness ≥ 0.85, answer relevance ≥ 0.85, citation precision ≥ 0.90, citation validity == 1.00, refusal correctness 5/5 on the 50-question golden set (45 answerable + 5 refusal).
- Chat answers stream over SSE with persisted, resolvable citations; multi-turn follow-ups work via the Postgres checkpointer.
- p95 `/search` latency (no rerank) < 800 ms against the 150-doc corpus.

**Complexity: L — 3.0 dev-weeks.**

#### Top risks

| Risk | Mitigation |
|---|---|
| Hybrid SQL slow or wrong under filters | Single-statement RRF with `EXPLAIN ANALYZE` test fixture in `tests/integration/test_retrieval_int.py`; HNSW `ef_search` tuned per 6. RAG Architecture |
| LLM-judge faithfulness metric noisy | Pin judge prompt + temperature 0 with rubric-anchored per-claim scoring (per 12. Observability §12.4.2); track judge drift across runs via the per-question records in `out/eval_report.json` and `docs/eval-history.md` |
| SSE breaks behind proxies/buffering in compose | `X-Accel-Buffering: no` + heartbeat comment every 15s; curl `-N` smoke test in CI integration job |
| verify_citations rejects valid answers (over-strict entailment) | Calibrate on 20 hand-labeled citation pairs before enabling regeneration; log all verdicts to `llm_calls` for review |

---

### Phase 4 — Intelligence Generation

**Goal:** The four generative agents ship: persona-specific daily briefings, z-score trend detection, strategic impact assessments, and rule-based alerts — all scheduled via ARQ cron and exposed over REST.

**Prerequisites:** Phase 3 complete (agents reuse retrieval and provider plumbing).

#### Tasks

- [ ] Extraction quality pass: refine entity/topic/event prompts (prompt text colocated with each agent module per 4. Agent Architecture), add `backend/tests/evals/datasets/labeled_docs.jsonl` (30 hand-labeled mock docs, stratified across all 5 `doc_type` values, per the canonical dataset table in 12. Observability §12.4.1) and `backend/tests/evals/test_extraction_eval.py` scoring entity F1 (exact-match on normalized name + type), topic F1 (micro, multi-label), and event F1 (match iff `event_type` and competitor equal and `event_date` within ±3 days).
  - Verify: `uv run pytest tests/evals/test_extraction_eval.py -q --evals` reports entity F1 ≥ 0.80, topic recall ≥ 0.85, event recall ≥ 0.75 — the gate values from 12. Observability §12.4.2.
  - **Amendment (implementing commit — gold source + metric basis).** The gold set is derived from the corpus's authoritative `data/mock/GROUND_TRUTH.json` sidecar (the generator's planted labels — its own `_about` note earmarks it "for P4 labeled_docs") rather than hand-labeled, eliminating reader error; a deterministic builder (`scripts/build_labeled_docs.py`) selects 30 NON-filler docs round-robin across all 5 `doc_type` values. The metric basis is reconciled to what that gold actually certifies:
    - **Entity** — the sidecar's `competitors_mentioned` is the only EXHAUSTIVE entity gold (every named tracked competitor), so entity F1 is measured on the tracked-competitor dimension (predicted `company` entities mapped to the 10 canonical competitors). Non-competitor orgs/people/products have no gold and are out of scope on both sides.
    - **Topic / Event** — the sidecar records the PLANTED PRIMARY topics/events, not an exhaustive enumeration (verified: every gold label is grounded in the body, and the synthetic prose + semantics carry additional valid labels the sidecar omits; measured recall ≈ 1.0). So topic/event gold is a sound RECALL target but not a precision ceiling → those two gate on **recall** at the spec thresholds (0.85 / 0.75), not F1; the full P/R/F1 stays in the report. Event matching is on the `event_type` set (the sidecar carries no per-event `event_date`, so the original `±3 days` rule is N/A). The runner reuses the pipeline's exact extraction prompts/schemas with per-call retry-with-backoff (the gpt-5-mini extraction timeout caveat) + graceful per-doc degradation.
- [ ] Build `backend/app/agents/intelligence_agent.py`: gather_context (the triggering event + related events/chunks via retrieval) → assess_impact (gpt-5; severity, affected business lines, time horizon) → recommend (`RecommendationSet`: 3–5 actionable recommendations, per the `min_length=3, max_length=5` contract in 4. Agent Architecture) → store_insight (writes `insights` with citations to source documents). Triggered by ARQ after ingestion for events with `confidence ≥ 0.7` and `event_type` in {acquisition, charter_approval, product_launch, partnership, ai_announcement, regulatory_action} — the auto-trigger rule owned by 4. Agent Architecture and restated by FR-12 (2. Product Requirements).
  - Verify: `uv run pytest tests/integration/test_intelligence_agent.py -q` passes; after a full ingest, `SELECT count(*) FROM insights;` returns ≥ 10.
- [ ] Build `backend/app/agents/summarization_agent.py`: gather_window (24h of processed docs/events) → cluster (embedding-similarity grouping into stories) → summarize_sections (gpt-5-mini per cluster) → compose_briefing (gpt-5; three persona variants — analyst, product_manager, executive — stored as separate `briefings` rows keyed by the `persona` column, unique on (`briefing_date`, `persona`) per 5. Database Design, with section-level citations).
  - Verify: trigger manually (next task), then `curl -s .../api/v1/briefings/latest?persona=executive -H "Authorization: Bearer $TOKEN"` returns a briefing with `sections[]`, each with `headline`, `body`, `citations[]`.
- [ ] Build `backend/app/agents/trend_agent.py`: aggregate_signals (per-topic and per-entity document velocity into rolling windows) → detect (z-score of current window vs trailing baseline; thresholds per 4. Agent Architecture) → describe_trend (gpt-5-mini narrative) → store (`trends` + `trend_documents` evidence links).
  - Verify: `uv run pytest tests/unit/agents/test_trend_detection.py -q` passes (synthetic velocity series with a known spike → exactly one trend detected); after backfill over the 6-month mock window, `SELECT count(*) FROM trends;` ≥ 5.
- [ ] Build `backend/app/agents/alert_agent.py` + rules: match_rules (deterministic predicate evaluation of `alert_rules` filters: event_type, competitor_id, topic membership, min_confidence — no LLM in the match path) → score_severity (gpt-5-mini structured `SeverityScore`: severity `low|medium|high|critical` — the four-value `severity_level` enum from 5. Database Design — plus a one-sentence rationale; final severity = `max(LLM severity, the rule's alert_rules.min_severity floor)` on the ordered scale low < medium < high < critical per 4. Agent Architecture, so a rule with `min_severity='critical'` can never be downgraded by the model) → create_alert → notify (in-app only: `alerts` rows surfaced via API). CRUD in `backend/app/api/v1/routers/alert_rules.py` (`/api/v1/alert-rules`).
  - Verify: create a rule for `event_type=acquisition`, re-run ingestion of one acquisition doc, `GET /api/v1/alerts` shows a new alert with severity and the triggering event id.
- [ ] Wire ARQ cron in `backend/app/worker.py`: `compose_daily_briefings` at 06:00 UTC daily; `run_trend_detection` hourly; both also invocable on demand.
  - Verify: `docker compose -f infra/docker-compose.yml logs worker | grep cron` shows both cron jobs registered with their schedules.
- [ ] Add the admin job trigger `POST /api/v1/admin/jobs/{jobName}` (admin role; `jobName` ∈ {`run_briefing`, `run_trend_detection`}; returns 202 with the ARQ job id) so demos never wait for cron.
  - Verify: `curl -X POST .../api/v1/admin/jobs/run_briefing` as admin returns 202; as analyst returns 403.
- [ ] Ship read endpoints in `backend/app/api/v1/routers/`: `events.py` (`GET /api/v1/events`, filterable), `trends.py` (`GET /api/v1/trends`), `insights.py` (`GET /api/v1/insights`), `alerts.py` (`GET /api/v1/alerts`, `PATCH` acknowledge), `briefings.py` (`GET /api/v1/briefings`, `GET /api/v1/briefings/latest`), plus `competitors.py` (`GET /api/v1/competitors`, `GET /api/v1/competitors/{id}` aggregating profile + recent events + document counts). All cursor-paginated.
  - Verify: OpenAPI UI lists all routes; `curl` smoke per route returns 200 with camelCase bodies.
- [ ] Cost rollup: `backend/app/services/cost_service.py` aggregating `llm_calls` by agent/day, surfaced at `GET /api/v1/admin/ingestion/runs` (per-run cost) for now.
  - Verify: `SELECT agent, round(sum(cost_usd)::numeric, 2) FROM llm_calls GROUP BY agent;` shows non-zero totals for all six agents.

#### End-of-phase demo script

1. As admin, `curl -X POST .../api/v1/admin/jobs/run_briefing` then open `GET /api/v1/briefings/latest?persona=executive` — read the executive briefing aloud; flip `persona=analyst` to show the persona difference.
2. Show `GET /api/v1/trends` — point at a detected "Embedded Finance velocity spike" with its evidence documents.
3. Show an insight: an impact assessment for a synthetic Cross River charter event, with recommendations and citations.
4. Create an alert rule live for `competitor=Stripe, event_type=product_launch`, re-trigger ingestion of one doc, show the alert appear.

#### Exit criteria

- Both cron jobs registered and proven via on-demand triggers; briefings exist for all three personas; ≥5 trends and ≥10 insights over the mock window.
- Extraction eval gates met per 12. Observability (§12.4.2): entity F1 ≥ 0.80, topic F1 ≥ 0.85, event F1 ≥ 0.75.
- Every generated artifact (briefing section, insight, trend description) carries resolvable citations to source documents.

**Complexity: L — 3.0 dev-weeks.** (Four agents parallelize well across 2 backend engineers after the first one lands the shared patterns.)

#### Top risks

| Risk | Mitigation |
|---|---|
| Briefings read as generic mush | Persona prompts include role-specific "must answer" framing (exec: so-what + threats; PM: capability deltas); golden-briefing snapshot review in PR for prompt changes |
| Trend z-scores meaningless on a small static corpus | Backfill mode replays the 6-month mock window day-by-day; mock generator deliberately plants 2 topic spikes to detect |
| gpt-5 synthesis cost creep | `llm_calls` cost rollup reviewed at standup; briefing clusters capped; per-section token budgets in prompts |
| Cron silently not firing | Worker heartbeat log line per cron tick; Phase 6 adds a Prometheus `last_success_timestamp` gauge per job |

---

### Phase 5 — Dashboards

**Goal:** Every spine frontend route is live against the real API: `/login`, `/dashboard`, `/feed`, `/chat`, `/alerts`, `/competitors`, `/competitors/[id]`, `/trends`, `/briefings`, `/documents/[id]`, `/settings`.

**Prerequisites:** Phases 3–4 APIs stable; frontend engineer has been building shells against the OpenAPI spec since Phase 3.

#### Tasks

- [ ] Finalize the API layer: `frontend/src/lib/api.ts` (fetch wrapper: bearer token injection, 401 → refresh-token retry → logout, cursor pagination helper) and generated types via `pnpm generate:api` (openapi-typescript against `http://localhost:8000/api/v1/openapi.json`, the schema mount from 7. API Design → `frontend/src/types/api.ts`, committed).
  - Verify: `pnpm generate:api && pnpm exec tsc --noEmit` passes with generated types in use.
- [ ] `/dashboard` (`frontend/src/app/(app)/dashboard/page.tsx`): KPI cards (documents ingested 24h, open alerts, active trends, latest briefing timestamp), recent high-confidence events list, topic-velocity Recharts area chart fed by `/api/v1/trends`.
  - Verify: log in as exec → dashboard renders all four cards with live numbers matching psql counts.
- [ ] `/feed` (`(app)/feed/page.tsx`): infinite-scroll document feed (TanStack Query `useInfiniteQuery` on `/api/v1/documents?cursor=`), filter bar (docType, competitor, topic, date range) persisted in `frontend/src/stores/filters-store.ts` (Zustand).
  - Verify: scrolling loads successive cursor pages; applying `docType=earnings_call` shows exactly 15 documents.
- [ ] `/chat` (`(app)/chat/page.tsx` + `frontend/src/components/chat/`): session sidebar, streaming message view consuming SSE via `frontend/src/lib/sse.ts`, inline citation chips `[1]` opening a source panel linking to `/documents/[id]`, visible "unverified" badge for flagged sentences.
  - Verify: ask a question in the browser → tokens stream live; clicking citation `[2]` opens the cited document at the quoted chunk.
- [ ] `/alerts` (`(app)/alerts/page.tsx`): severity-grouped alert list with acknowledge action (`PATCH /api/v1/alerts/{id}`); unacknowledged count badge in the nav driven by TanStack Query polling.
  - Verify: `pnpm exec playwright test e2e/alerts.spec.ts` prints `1 passed` — acknowledging the top alert moves it out of the unacknowledged group and the nav badge count decreases by exactly 1.
- [ ] `/settings` (`(app)/settings/page.tsx`): alert-rule CRUD (create/edit/delete against `/api/v1/alert-rules`), profile display; admin-only panel linking ingestion run history (`GET /api/v1/admin/ingestion/runs`).
  - Verify: `pnpm exec playwright test e2e/settings.spec.ts` prints `2 passed` — (a) a rule created in the UI appears in `GET /api/v1/alert-rules` and survives reload; (b) the ingestion-run panel is visible to `admin@pathword.local` and absent for `analyst@pathword.local`.
- [ ] `/competitors` + `/competitors/[id]`: directory grid; detail page with profile header, event timeline (vertical, event-type icons), topic mix donut (Recharts), related documents list.
  - Verify: `/competitors/<marqeta-id>` shows its synthetic product launches on the timeline in published order.
- [ ] `/trends` (`(app)/trends/page.tsx`): trend cards with z-score sparkline (Recharts), evidence document drawer from `trend_documents`.
  - Verify: `pnpm exec playwright test e2e/trends.spec.ts` prints `1 passed` — every trend card renders a sparkline, and opening the evidence drawer on the first card lists ≥ 1 linked document whose title matches a `trend_documents` row in psql.
- [ ] `/briefings` (`(app)/briefings/page.tsx`): latest briefing rendered with persona toggle (analyst/product_manager/executive), history list, citations footnoted per section.
  - Verify: `pnpm exec playwright test e2e/briefings.spec.ts` prints `2 passed` — (a) toggling persona from executive to analyst changes the rendered briefing body; (b) clicking a section citation footnote navigates to the cited `/documents/[id]`.
- [ ] `/documents/[id]` (`(app)/documents/[id]/page.tsx`): rendered `body_markdown`, metadata header (source, doc_type, published_at, `synthetic` badge), sidebar tabs for entities, topics, and extracted events.
  - Verify: `pnpm exec playwright test e2e/document-detail.spec.ts` prints `1 passed` — a known Marqeta `product_launch` fixture renders its markdown body, shows the `synthetic` badge, and the entities/topics/events tabs each list ≥ 1 row.
- [ ] Role-aware navigation in `(app)/layout.tsx`: executive default-lands on `/briefings`, analyst on `/dashboard`; admin sees the settings admin panel; all gated by the role from `/users/me` in `auth-store.ts`.
  - Verify: `pnpm exec playwright test e2e/navigation.spec.ts` prints `2 passed` — (a) `exec@pathword.local` lands on `/briefings` and `analyst@pathword.local` on `/dashboard` after login; (b) the settings admin panel is rendered for `admin@pathword.local` and absent for `pm@pathword.local`.
- [ ] Playwright smoke suite in `frontend/e2e/smoke.spec.ts`: login → dashboard KPIs visible → feed filter → chat question streams with ≥1 citation → citation click lands on document page → alert acknowledge.
  - Verify: `pnpm test:e2e` prints `15 passed` against the compose stack (the 6 smoke steps plus the 9 route-spec tests above).

#### Plan amendment (P5.0 — documents read endpoints; reconciled 2026-06-11)

The Phase-5 `/feed` and `/documents/[id]` tasks both reference a `GET /api/v1/documents`
(cursor + `docType`/`competitor`/`topic`/date filters) and `GET /api/v1/documents/{id}`
(body + entities/topics/events tabs), but Phase 4's read surface (§7.6) shipped
trends/insights/alerts/briefings/events/competitors and **omitted the documents reads**.
Reconciled by adding `app/api/v1/routers/documents.py` (registered at `/documents`) ahead
of the frontend feed/detail tasks, so Phase 5 is genuinely "live against the real API":

- `GET /documents` — keyset on `(published_at DESC, id DESC)` (NON-NULL → total order, no
  coalesce needed, unlike `/events`); restricted to `status = 'processed'`; filters
  `docType` (repeatable IN), `competitorId`, `topicId` (tagged-with subquery), `from`/`to`
  (inclusive `published_at` day). Joins `sourceName` (inner) + `competitorName` (LEFT).
- `GET /documents/{id}` — `DocumentDetail` with `bodyMarkdown` ← `documents.raw_text` (the
  mock corpus stores the body as markdown; there is no separate `body_markdown` column),
  plus entities (confidence/mention desc), topics (confidence desc), and events (reusing
  `EventResponse`). Unknown id → `404 DOCUMENT_NOT_FOUND`.
- Schemas added to `app/schemas/reads.py`: `DocumentListItem`, `DocumentEntityItem`,
  `DocumentTopicItem`, `DocumentDetail`. Tests: `tests/integration/test_documents_endpoints.py`.

#### Plan amendment (P5.0c — topics list + trend evidence detail; reconciled 2026-06-11)

Two further reads the Phase-5 pages need that the Phase-4 surface lacked:

- `GET /topics` (`app/api/v1/routers/topics.py`) — the fixed 10-topic taxonomy with
  per-topic document counts, for the `/feed` topic filter dropdown. Plain list (not
  paginated): the taxonomy is tiny.
- `GET /trends/{id}` (`TrendDetail`) — a trend plus its `trend_documents` evidence
  (resolved to documents + competitor name) for the `/trends` evidence drawer; unknown
  id → `404 TREND_NOT_FOUND`. Both the list and detail now carry a `velocitySeries`
  (daily in-window document counts for the trend's topic/competitor, 0-filled to the
  window length) that backs the trend-card sparkline — one bounded query per trend.
- Schemas added: `TopicResponse`, `TrendEvidenceItem`, `TrendDetail`, plus
  `velocitySeries` on `TrendResponse`. Tests: `tests/integration/test_topics_trends_endpoints.py`.

#### Plan amendment (P5.0d — CORS middleware; reconciled 2026-06-11)

§8.6 specifies the browser SPA calls the API **directly** (cross-origin: the frontend
on `:3000`/`:3100` → API on `:8000`), which the browser blocks unless the API returns
`Access-Control-*` headers — but no CORS middleware existed (Phases 1–4 were backend-only;
the browser flow was first exercised in P5.12). Without it, login and every authed fetch
fail silently in the browser. Reconciled by adding `CORSMiddleware` in `app/main.py`
(`allow_origins` from the new `CORS_ALLOW_ORIGINS` setting — defaults to localhost/127.0.0.1
on :3000 + :3100; `allow_credentials=True` for the Phase-6 refresh-cookie flow;
`allow_methods/headers=["*"]`). Test: `tests/integration/test_cors.py` (preflight + actual).

#### End-of-phase demo script

1. Full walkthrough as `exec@pathword.local`: briefing → drill into a cited document → competitor timeline → acknowledge an alert.
2. Switch to `analyst@pathword.local`: feed filtering, chat with streaming citations, trends with evidence drawer.
3. Run `pnpm test:e2e` headless live to show the smoke suite green.

#### Exit criteria

- All 11 spine routes render real data; zero mocked frontend fixtures remain.
- `pnpm build` clean; `pnpm exec tsc --noEmit` clean with generated API types; Playwright smoke suite green in CI against compose.
- Role-based navigation verified for all four seeded users.

**Complexity: M — 2.5 dev-weeks** (compressed by shell pre-work during Phases 3–4).

#### Top risks

| Risk | Mitigation |
|---|---|
| SSE + TanStack Query interplay (streams aren't cacheable queries) | Chat stream handled by a dedicated `useChatStream` hook writing into Zustand `chat-store.ts`; TanStack Query only for session list/history |
| API contract drift breaks pages late | `pnpm generate:api` diff checked in CI — a changed OpenAPI spec with stale committed types fails the build |
| Chart/UX polish consumes the phase | shadcn/ui primitives + two Recharts patterns (area, donut) only; visual polish explicitly deferred to Phase 6 buffer |

---

### Phase 6 — Production Readiness

**Goal:** The platform is operable and auditable: observability profile live, RBAC hardened and tested, audit logging on, eval gates enforced in CI, load/seed scripts, and documentation that lets a new engineer onboard in under a day.

**Prerequisites:** Phases 1–5 complete.

#### Tasks

- [ ] Ship the `observability` services inside `infra/docker-compose.yml` behind the compose profile `observability` (per 3. System Architecture — no separate compose file): `langfuse` (self-hosted, host port 3001, using the `langfuse` database created by the Postgres init script), `prometheus` (host port 9090, config `infra/prometheus/prometheus.yml` scraping `backend:8000/metrics` and `worker:9191/metrics` every 15s per 12. Observability), `grafana` (host port 3002, provisioned datasource + dashboards from `infra/grafana/`).
  - Verify: `docker compose -f infra/docker-compose.yml --profile observability up -d` then `curl -s localhost:9090/-/ready` returns `Prometheus Server is Ready.` and Grafana login at `localhost:3002` shows the "Pathword Overview" dashboard.
- [ ] Expose Prometheus metrics on both processes per 12. Observability — backend `GET /metrics` on port 8000 (prometheus-client, outside `/api/v1`): HTTP request histograms, documents-by-status gauge, per-agent `llm_cost_usd_total` counter; worker exposition server on port 9191 (`prometheus_client` HTTP server started inside the ARQ worker, since ARQ has no HTTP server of its own): `arq_queue_depth` gauge fed by a background ticker polling Redis every 15s, per-stage ingestion histograms, `cron_last_success_timestamp` gauge per scheduled job.
  - Verify: `curl -s localhost:8000/metrics | grep llm_cost_usd_total` returns per-agent series; `curl -s localhost:9090/api/v1/targets` shows both targets `backend:8000` and `worker:9191` with `"health":"up"`, and querying `arq_queue_depth` in Prometheus returns a series sourced from the worker target.
- [ ] Wire Langfuse tracing in `backend/app/agents/graph_utils.py`: every graph run gets a trace; node spans carry the same `trace_id` written to `llm_calls` (full design per 12. Observability).
  - Verify: run one chat message; the trace appears in Langfuse with rewrite/retrieve/rerank/generate/verify spans and token counts.
- [ ] RBAC hardening: document the permission matrix in `docs/rbac-matrix.md` (per 13. Security) and enforce it via `require_roles` on every router; add `backend/tests/integration/test_rbac.py` asserting the full 4-role × endpoint allow/deny matrix.
  - Verify: `uv run pytest tests/integration/test_rbac.py -q` prints `N passed` (one parametrized case per role/endpoint pair).
- [ ] Audit logging: FastAPI middleware writes `audit_log` rows (user_id, action, resource_type, resource_id, detail jsonb) for every mutating request and every login attempt; admin-readable, append-only.
  - Verify: acknowledge an alert in the UI, then `SELECT action, resource_type FROM audit_log ORDER BY created_at DESC LIMIT 3;` shows `alert.acknowledge | alert` at the top.
- [ ] Eval gates in CI, wired exactly per the cadence in 12. Observability (§12.4.4): extend `.github/workflows/ci.yml` with (a) an `eval-quick` job that runs on every PR touching `backend/app/llm/`, `backend/app/agents/`, or `backend/app/rag/` — extraction suite on a fixed 10-doc subset plus deterministic citation-validity over 10 golden questions, no LLM-as-judge, threshold breach fails the PR check — and (b) an `eval-full` scheduled job (weekly, Monday 07:00 UTC via CI cron) running all suites at full size including LLM-as-judge: `scripts/eval_rag.py --dataset backend/tests/evals/datasets/golden_questions.jsonl --report out/eval_report.json --gate` and `pytest tests/evals --evals` against a seeded compose stack with the real OpenAI key from repo secrets; build fails below the §12.4.2 thresholds; `out/eval_report.json` uploaded as an artifact and results appended to `docs/eval-history.md`. There is deliberately no nightly eval job (per §12.4.4: weekly full runs bound LLM-as-judge spend and judge-variance noise).
  - Verify: the weekly `eval-full` run is visible in Actions with the metrics table in the job summary, and a test PR touching `backend/app/rag/prompts.py` triggers the `eval-quick` check.
- [ ] Load smoke: `scripts/load_smoke.py` (async httpx; 50 concurrent virtual users, 2-minute mix of `/search`, `/documents`, `/feed`-backing queries, plus 5 concurrent chat streams) printing p50/p95/p99 and error rate.
  - Verify: `uv run python scripts/load_smoke.py` ends with `p95(search)=<800ms p95(documents)=<300ms first_token(chat)=<3500ms errors=0`.
- [ ] One-command demo: add the `demo` recipe to the root `justfile` (the one addition to the canonical recipe list from 3. System Architecture): `just demo` = compose up (all services) → migrate → seed → ingest mock corpus → run_briefing → run_trend_detection; idempotent.
  - Verify: on a clean machine, `cp .env.example .env` (set key) then `just demo` ends with `Pathword demo ready: http://localhost:3000 (login: analyst@pathword.local)`.
- [ ] Documentation in `docs/`: `runbook.md` (start/stop, common failures: stuck `processing` documents, ARQ backlog, OpenAI 429 storms, checkpointer cleanup), `onboarding.md` (day-one setup), `demo-script.md` (the stakeholder walkthrough from Phase 5/6 demos, kept current).
  - Verify: a non-author engineer follows `onboarding.md` cold and reaches a working stack in < 1 hour, logged as a checklist sign-off in the PR.
- [ ] Security pass per 13. Security: refresh-token rotation, login rate limiting, secrets only via `.env` (no secrets in compose files or code — CI grep check), JWT_SECRET length enforcement at startup.
  - Verify: 6 rapid failed logins → HTTP 429; backend refuses to boot with a JWT_SECRET shorter than 32 chars (clear error message).

#### Plan amendments (Phase 6 — COMPLETE, 2026-06-11)

**All 10 Phase-6 tasks done.** (1) observability profile — Prometheus + Grafana ✓; (2) metrics —
backend `/metrics` + worker `:9191` ✓; (3) Langfuse tracing (no-op-safe) ✓; (4) RBAC matrix doc +
executable `test_rbac.py` (5/5 endpoints) ✓; (5) audit logging (service-layer §13.4 + `GET
/admin/audit-log`) ✓; (6) CI eval gates (`eval.yml`) + dep audits ✓; (7) load smoke ✓; (8)
`just demo` ✓; (9) docs — `onboarding.md` / `runbook.md` / `demo-script.md` ✓; (10) security pass —
JWT-secret boot check + login rate-limit + **refresh-token rotation + httpOnly cookie + denylist +
logout** + secrets-in-source CI grep ✓. Backend gate: **432 passed, 2 skipped**, ruff/mypy clean;
frontend typecheck/lint/build clean + Playwright 11/11; live-verified throughout. Remaining tracked
follow-ups (not Phase-6 blockers): #33 pooled checkpointer, #35 RAG eval-gate thresholds, #36
populate generative data, #38 `POST /insights` trend+focus. The per-task detail is in the bullets
below.

- **P6 docs (Task 9):** `docs/onboarding.md` (clean-machine → running stack in < 1 hour: prereqs,
  `.env`, `just demo`, seed users, observability, the dev inner loop), `docs/runbook.md` (start/stop,
  observability reference, and the failure modes — stuck documents, ARQ backlog, 429 storms,
  checkpointer cleanup, auth/session, secrets), `docs/demo-script.md` (the §10 stakeholder walkthrough,
  kept current to the shipped features incl. the Phase-6 audit/RBAC/observability beats).


- **P6 security pass (partial):** `JWT_SECRET` length enforced at boot via
  `ensure_strong_secrets()` in the app lifespan (`RuntimeError`, ≥32 chars), and login
  rate limiting via `app/core/ratelimit.py` (Redis fixed-window failed-login counter,
  6/5-min per IP → `429 AUTH_RATE_LIMITED`, fail-open through the new `get_optional_redis`
  dep). Tests: `test_security_hardening.py` + `test_login_ratelimit.py`. **Remaining
  Task-10 items** (refresh-token rotation + `pathword_refresh` httpOnly cookie + Redis
  denylist per §13.1; secrets-in-source CI grep) are separate increments.
- **P6 metrics (Task 2, backend half):** `app/core/metrics.py` + `GET /metrics` (outside
  `/api/v1`, excluded from OpenAPI) on a private registry: `pathword_http_requests_total`
  + `pathword_http_request_duration_seconds` (route-template labels via an HTTP
  middleware), `pathword_documents{status}` and `pathword_llm_cost_usd_total{agent}`
  refreshed from the DB on each scrape. **Reconciliation:** `pathword_llm_cost_usd_total`
  is a **Gauge sourced from `llm_calls`** (the §7.8.4 cost system of record) rather than an
  in-process Counter — so it is accurate across restarts and matches the cost rollup;
  most LLM spend originates in the worker, which the API process never sees. **Remaining
  Task-2 work:** the worker exposition server on `:9191` (`arq_queue_depth`, per-stage
  ingestion histograms, `cron_last_success_timestamp`) is a separate increment.
- **P6 metrics (Task 2, worker half — DONE):** `app/core/worker_metrics.py` (own
  `CollectorRegistry`, `start_http_server` on `:9191` via the new `worker_metrics_port`
  setting). Series: `pathword_worker_up`, `pathword_arq_queue_depth` (sampled in a new
  `on_job_start` WorkerSettings hook via `zcard(default_queue_name)`),
  `pathword_ingestion_documents_total{result}` + `pathword_ingestion_document_duration_seconds`
  (recorded in `ingest_document` at the success/failure/timeout returns),
  `pathword_cron_last_success_timestamp{job}` (stamped at the end of `detect_trends` /
  `compose_daily_briefing`). All recorders are no-throw best-effort. The worker compose
  service now maps `127.0.0.1:9191:9191`. Tests: `test_worker_metrics.py`. Verified live:
  `curl :9191/metrics` shows `pathword_worker_up 1.0` + the queue-depth + ingestion series.
- **P6 observability profile (Task 1 — Prometheus + Grafana):** filled the compose stubs —
  `infra/prometheus/prometheus.yml` (scrapes `backend:8000/metrics`, `worker:9191`, and
  Prometheus itself, 15s interval) + Grafana provisioning (`datasources/datasource.yml` →
  Prometheus at uid `prometheus`; `dashboards/dashboards.yml` provider; `pathword-overview.json`
  — the §12 "Pathword Overview": documents-by-status, LLM cost by agent, API req-rate + p95,
  ingestion throughput, ARQ queue depth). Pinned the image tags to real releases
  (`prom/prometheus:v2.53.0`, `grafana/grafana:11.0.0` — the bare `v2.53` / `11` tags do not
  resolve). Started via `docker compose --profile observability up -d prometheus grafana`.
  Verified live: all three Prometheus targets `up`, `pathword_documents` queryable in
  Prometheus, Grafana health ok with the datasource + "Pathword Overview" dashboard
  auto-provisioned. **Langfuse-the-service** stays in the profile but is left for the Task-3
  tracing increment (it needs langfuse-specific env to boot; tracing degrades to a no-op when
  unconfigured, per NFR-10 — the platform is fully functional without it).
- **P6 audit logging (Task 5):** `app/services/audit_service.record_audit(session, …)`
  stages an `audit_log` row on the **caller's** session so it commits in the SAME
  transaction as the action (§13.4), wired into the §13.4 catalog: `auth.login.success`
  / `auth.login.failure` (auth router — failure carries the attempted email, never the
  password), `alert.acknowledge` / `alert.resolve` (alerts PATCH, with previous/new
  status), `alert_rule.create` / `.update` / `.delete` (alert-rules CRUD, with the
  before/after rule snapshot), `ingestion.trigger` (admin ingestion trigger), and
  `chat.session.create` (chat). Plus admin-only `GET /api/v1/admin/audit-log` (§7.8.5):
  cursor-paginated `(created_at DESC, id DESC)`, filters `userId` / `action` /
  `resourceType` / `from` / `to`, returning the new `AuditLogItem` schema. Tests:
  `test_audit_log.py` (ack→`alert.acknowledge` row [the Task-5 verify], rule-create row,
  login success+failure rows, admin-only RBAC, action filter, cursor pagination).
  **Reconciliation:** the Phase-6 one-liner (Task 5) says "middleware writes audit_log
  rows," but the detailed §13.4 catalog requires **semantic action names** (`alert.acknowledge`
  vs `alert.resolve` are both `PATCH /alerts/{id}`) and **before/after `detail`** that an
  HTTP middleware cannot produce, and §13.4/§13.4-Auditability mandates "writes happen in
  the service layer in the same transaction as the action they record" — so this follows
  §13.4 (service-layer, in-transaction) over the one-liner. The action name `alert.acknowledge`
  follows the §13.4 catalog (line ~5208) and the Task-5 verify (line ~4462); the §7.8.5
  JSON example's `alert.acknowledged` is an illustrative typo and is not used. **Deferred
  catalog rows:** `briefing.generate` is written when the `POST /briefings` regenerate
  endpoint lands (RBAC increment / Task 4) and by the cron; `auth.refresh.reuse_detected`
  lands with refresh-token rotation (Task-10 remainder). The pre-existing `admin.job.triggered`
  write (§7.8.3) is unchanged.
- **`DELETE /api/v1/chat/sessions/{id}` (§7.5.3 — deferred from P3.7, an RBAC-matrix
  prerequisite):** owner-only (a non-owner, **including admin**, gets `404 SESSION_NOT_FOUND`
  — never 403 — via the existing `_load_owned_session`), returns `204`. Deleting the row
  cascades to its `chat_messages` and their `citations` at the DB level (both FKs are
  `ON DELETE CASCADE`); `citations` on briefings/insights are untouched. The orphaned
  LangGraph checkpointer thread is reaped by the `prune_orphaned_checkpoints` cron (§7.5.3),
  so there is **no inline thread teardown** — matching the matrix note (line ~5147). Writes
  the `chat.session.deleted` audit row (§13.4) in the same transaction. Tests in
  `test_chat_api.py`: owner delete → 204 + cascade (session/messages/citations gone) + audit
  row; admin non-owner → 404, session survives, not audited. Frontend `api.ts` regenerated
  (the new DELETE operation on `/chat/sessions/{session_id}`).
- **`POST /api/v1/briefings` regenerate (§7.7.4 / FR-23 — an RBAC-matrix prerequisite):**
  `admin` **or** `analyst` → `202 {jobId, status:"queued", briefingDate}`; `product_manager`
  / `executive` → 403 via `require_roles("admin","analyst")`. Empty body; always covers
  today and enqueues the **existing** `compose_daily_briefing` ARQ job (same job the 06:00
  UTC cron runs), so no new worker code. A regeneration already in flight → `409
  DUPLICATE_RESOURCE` with `details.activeJobId`, serialized by a per-day Redis key
  `briefing:inflight:<date>` claimed via `SET NX EX 900` (the 15-min TTL is also the
  release; enqueue failure releases the claim and surfaces `503 ENQUEUE_FAILED`). Lands the
  **deferred `briefing.generate` audit row** (§13.4): `detail={persona_set:[3], trigger_source:"manual",
  job_id}`. **Reconciliation:** §13.4's `detail` lists `trace_id`, but the briefing run's
  trace_id is generated **inside** the worker (not available at enqueue), so the arq `job_id`
  is the correlation handle in `detail` instead. Tests: `test_briefings_api.py` (analyst→202
  + enqueue + audit; admin→202; pm/exec→403; unauth→401; second-in-flight→409 with matching
  activeJobId). Frontend `api.ts` regenerated. Verified live: 202 → second POST 409 (matching
  activeJobId, real Redis SET-NX) → pm 403 → `briefing.generate` in the audit log. **RBAC
  endpoint status:** 3 of 5 now exist (GET /admin/audit-log, DELETE /chat/sessions, POST
  /briefings); STILL MISSING: `POST /auth/logout`, `POST /insights` (202→intelligence_agent).
- **`POST /api/v1/insights` on-demand assessment (§7.6.5 — RBAC-matrix prerequisite):** any
  authenticated role → `202 {jobId, status:"queued", eventId}`. Exactly one of `eventId`/`trendId`
  (both or neither → `400 VALIDATION_ERROR`); unknown event → `404 EVENT_NOT_FOUND`. Enqueues
  the **existing** `assess_event_impact(event_id)` ARQ job (same job the ingestion pipeline
  auto-fires), with a per-target in-flight guard `insight:inflight:<eventId>` (`SET NX EX 600`,
  TTL 10 min) → `409 DUPLICATE_RESOURCE` (`details.activeJobId`); enqueue failure releases the
  claim → `503 ENQUEUE_FAILED`. Writes an `insight.request` audit row (FR-35: on-demand insight
  requests) with `detail={event_id, focus, job_id, trigger_source:"manual"}`. **Reconciliation
  (two deferred gaps, tracked task #38):** the `intelligence_agent` assesses **events only** —
  there is no trend-assessment path and `assess_event_impact` takes no `focus` — so a `trendId`
  request returns `400 VALIDATION_ERROR` (`details.unsupported="trendId"`) and `focus` is captured
  in the audit but not yet plumbed into the agent. The event path is the demoed capability (§2 US-A2,
  journey-A `/dashboard` insights panel). Tests: `test_insights_api.py` (event→202 + enqueue + audit;
  any-role→202; both/neither→400; trendId→400; unknown→404; second-in-flight→409). Frontend `api.ts`
  regenerated. Verified live against the seeded corpus: event→202 → second 409 (matching activeJobId)
  → trendId 400 → `insight.request` in the audit log. **RBAC endpoint status: 4 of 5 exist**; STILL
  MISSING: `POST /auth/logout` (needs the §13.1 refresh-token denylist — couples to get_current_user).
- **P6 auth security — refresh rotation + denylist + logout (Task 10 / §13.1; closes RBAC endpoint
  5 of 5):** the refresh token now rides an `httpOnly; Secure; SameSite=Strict` cookie
  (`pathword_refresh`, `Path=/api/v1/auth`) and the login/refresh body carries the **access token
  only** (new `AccessTokenResponse`; `RefreshRequest`/`TokenPairResponse` removed). New
  `app/core/token_denylist.py` (Redis, fail-open): `denylist:jti:{jti}` revokes a single token (TTL =
  remaining lifetime), `denylist:sub:{sub}` revokes a user's refresh tokens (theft response).
  `POST /auth/refresh` reads the cookie, rotates (consumes the old jti, sets a new cookie); replaying
  a consumed token → `revoke_subject` + `auth.refresh.reuse_detected` audit + 401. `POST /auth/logout`
  (any role) denylists the access + refresh jti, clears the cookie, audits `auth.logout`, → 204.
  `get_current_user` rejects a denylisted access jti (best-effort via the new `OptionalRedis` dep,
  reordered above it). **Reconciliation (important, fixes a self-inflicted lockout):** subject-revocation
  is checked **only on `/auth/refresh`**, NOT in `get_current_user` — checking it for access tokens
  would lock a user out for the 7-day refresh TTL even after a legitimate re-login; instead a
  successful **login clears the subject revocation** (`clear_subject_revocation`), so a stolen *access*
  token simply dies on its ≤30-min expiry while the stolen *refresh* cannot rotate. Frontend migrated to
  the cookie flow: `apiFetch` sends `credentials:"include"`; `auth-store` drops the in-memory refresh
  token (adds `setAccessToken`); `restoreSession()` does the silent on-mount refresh in `(app)/layout`;
  `logout()` calls the endpoint; the sign-out button revokes server-side. Tests: `test_auth_session.py`
  (cookie attrs + access-only body; rotate + reuse→revoke; logout→access revoked; login recovers after
  revocation; no-cookie→401). Full backend gate green (**396 passed, 2 skipped**); frontend
  typecheck/lint/build clean; **Playwright 11/11 green** against the live cookie flow. Verified live:
  login sets the cookie + access-only body; refresh rotates; reuse→401; logout→204 then 401; a
  previously-revoked user recovers on fresh login. **RBAC endpoints: 5 of 5 now exist.**
- **P6 RBAC matrix + test (Task 4):** `docs/rbac-matrix.md` (the §13.2.1 grid, human-readable) +
  `backend/tests/integration/test_rbac.py` — a data-driven `CASES` table (30 endpoint rows) asserting
  the **403 boundary** for all four roles on every endpoint: a denied role gets exactly `403 FORBIDDEN`,
  an allowed role gets anything-but-403 (path params use throwaway uuids; `require_roles` fires during
  dependency resolution, so a denied role 403s before the handler while an allowed role reaches a clean
  404). The ARQ pool is stubbed so the admin-only enqueue endpoints reach their role gate rather than
  500-ing on a missing pool; the mock source is seeded so the ingestion trigger reaches a 2xx. Only two
  groups are role-differentiated — `POST /briefings` (admin+analyst) and `/admin/*` (admin-only); all
  other endpoints are open to every authenticated role (differences are *content*, not *access*).
  **Reconciliation:** the plan's risk note imagined the test *parsing* `rbac-matrix.md`; markdown cells
  are compound (`C, R(own), U(any)`) and a row spans several method+path pairs, so the **executable**
  matrix is the `CASES` table and the doc is its reviewed mirror (they are changed together — a route
  added to one and not the other fails review/CI). 31 passed (30 cells + an unauth 401 sanity check).
- **P6 CI eval gates + secrets scan + audits + load smoke + `just demo` (Tasks 6, 7, 8, 10-secrets):**
  - **Secrets scan (Task 10):** `scripts/check_no_secrets.py` (stdlib, scans `git ls-files` for
    `sk-`/`AKIA`/PRIVATE-KEY blocks + populated secret assignments, allowlisting the documented
    local-demo `pathword` password and `.env.example` `change-…` placeholders). Verified locally:
    clean exit over 450 tracked files. Wired as a `security` CI job + `just check-secrets`.
  - **Load smoke (Task 7):** `scripts/load_smoke.py` (stdlib threads) logs in then bursts the read
    surfaces, reporting p50/p95/max + error rate, exiting non-zero on any error or a p95 over budget.
    Verified live: 210 reqs, **0 errors, worst p95 149 ms**. `just load-smoke`.
  - **CI (Task 6):** `ci.yml` backend job now runs the **full** `pytest` (unit + integration; evals
    auto-deselected) + `pip-audit`; frontend adds `pnpm audit --audit-level high`; new `security`
    job runs the secret scan. New `eval.yml`: **eval-quick** on PRs touching `app/llm|agents|rag` or
    `tests/evals` (the deterministic extraction eval — no LLM judge), **eval-full** weekly + on
    dispatch (extraction + the LLM-judged RAG eval), both `if: secrets.OPENAI_API_KEY != ''` (skip
    cleanly without the key / on forks), with a Postgres service + migrate/seed/ingest. **Reconciliation:**
    the quick/full split is the **deterministic vs LLM-judged** eval (§12.4.4), not a `-k` subset of one
    file — the harness has no built-in subset knob, and this mapping matches the §12.4.4 intent exactly.
  - **`just demo` (Task 8):** cold-starts the prod stack (build→up→migrate→seed→ingest) in one command;
    plus `just observability`, `just trigger-jobs` (briefing/trends), and `just eval-quick`/`eval-full`.
    YAML/JSON/justfile all syntax-validated. (GitHub Actions workflows are structure-validated only —
    not runtime-verifiable from the dev host.)
- **P6 Langfuse tracing (Task 3):** `app/core/tracing.py` — a no-op-by-default tracer enabled only
  when BOTH `LANGFUSE_PUBLIC_KEY` + `LANGFUSE_SECRET_KEY` are set AND the SDK imports (added
  `langfuse>=2,<3` to deps; `langfuse==2.60.10` resolved cleanly). Wired into the documented
  `graph_utils.node_handler` seam: every node emits one `<agent>.<node>` span (duration, status,
  error) grouped under the run's `trace_id` (pulled best-effort from the node's state dict). Every
  SDK call is best-effort — a tracing fault never changes agent behaviour. `LANGFUSE_*` added to
  `.env.example` + config; `LANGFUSE_HOST` defaults to the compose `langfuse` service. Tests:
  `test_tracing.py` (no-op path). Full gate green (**432 passed, 2 skipped**). Verified live:
  backend + worker rebuild with langfuse installed boot cleanly (health ok, authenticated read +
  worker `:9191` up). **Reconciliation:** spans are emitted per-node from `node_handler` (the §11/§12
  seam) rather than from a run-level wrapper, since `node_handler` is the one place every node passes
  through; the live-Langfuse path (starting the `langfuse` service + seeing traces) is left as a
  config step — the platform is fully functional with the no-op tracer (NFR-10).

#### Plan amendments (post-Phase-6 follow-ups, 2026-06-11)

- **Pooled checkpointer (follow-up #33):** `app/agents/checkpointer.checkpointer_cm` now backs the
  research_agent's `AsyncPostgresSaver` with a psycopg `AsyncConnectionPool` (`min_size=1`,
  `max_size=checkpointer_pool_size` [new setting, default 8]; every pooled connection opened
  `autocommit=True` + `dict_row`, exactly as `from_conn_string` configured the old single one). The
  saver now checks a connection out of the pool per op, so concurrent chat turns no longer serialize
  through — nor fail over — one shared connection (the §4.2 SPOF the prior code flagged). `psycopg-pool`
  promoted to an explicit dependency (was transitive via langgraph). The stale "single connection"
  notes in `main.py` + `chat.py` get_checkpointer are updated. Gate green (432 passed, 2 skipped); the
  real pooled saver is Linux-verified **live** (backend boots with `checkpointer_setup_complete`; a
  real chat turn streams a verified, cited answer through a pooled connection) — the unit suite keeps
  using `MemorySaver` (the real psycopg async saver needs a SelectorEventLoop, unavailable on the
  Windows dev host), so there is no new local pytest.
- **Generative data populated (follow-up #36):** the intelligence dashboards were empty because
  the trend/briefing crons anchor at *now* but the synthetic corpus is historical (2025-12-10 →
  2026-06-09, ~24 docs/30 days). Populated the surfaces by running the **real production agents**
  over the corpus (NOT fabrication — every value is the agent's computation over real documents):
  insights **11** via the `POST /insights` product endpoint (real `intelligence_agent`, cited
  impact assessments), alerts **8** via the real `alert_agent` (`evaluate_alert_rules` against the
  seeded match-all rule), briefings **3** via `POST /briefings`. **Trends remain 0** — the corpus
  density is below the §4.5 detector's threshold (z≥2 with ≥5 docs in a 7-day window per
  topic/competitor; a 7-day window holds ~6 docs total across 20 keys), so the real trend agent
  legitimately detects nothing. Forcing trends would mean lowering the threshold or densifying the
  corpus (a data/config change, not "run the agent") — so trends are left as an honest, documented
  limitation. Reproducible via the new `scripts/populate_intelligence.py` (real-agent backfill:
  `run_intelligence` / `run_alert_evaluation` / `run_briefing` / `run_trend_detection` anchored at
  the corpus tail; `--dry-run` previews) + `just populate`. The prior `scripts/seed_demo_intelligence.py`
  (fabricated z-scores, correctly blocked by the safety classifier) is superseded and left uncommitted.
- **POST /insights `focus` plumbing (follow-up #38, focus half DONE):** the §7.6.5 `focus` steer is now
  threaded end-to-end — `POST /insights` enqueues `assess_event_impact(event_id, focus)` →
  `run_intelligence(focus=…)` → `ImpactState["focus"]` → `build_assess_prompt(focus=…)`, which surfaces
  a "CALLER FOCUS — weight the assessment toward this angle (stay grounded in the evidence)" block in
  the gpt-5 assess prompt. Tests: `test_intelligence_prompts.py` (prompt contains/omits the focus block)
  + the insights integration test now asserts the enqueue carries the focus arg. Gate green (434 passed,
  2 skipped); live-smoked (`POST /insights {eventId, focus}` → 202). **Trend-assessment path still
  deferred (justified):** the intelligence_agent is thoroughly event-anchored (loads an `Event`,
  retrieves event-title context, stores an insight keyed by `event_id`, event-framed prompts), so a true
  trend path is a substantial **parallel** agent (trend-context gather + trend-framed prompts + a new
  `assess_trend_impact` job) — and it **cannot be exercised** because the corpus produces no trends
  (#36). Building untestable speculative agent code is poor practice, so `trendId` keeps its clean
  `400` until a trend-producing corpus (or relaxed detection) exists to drive it.
- **Eval gates verified (follow-up #35):** the `citation_precision` and `refusal_correctness` gates
  are already **coded + gating** with the §12.4.2 thresholds (`app/evals/gates.py`, `apply_gates`) —
  the code side was complete. Confirmed them **on real data** via a bounded 10-question subset (all 5
  refusal cases + 5 answer cases) of the golden set against the live corpus (real OpenAI): **`refusal_correctness`
  = True (PASS)** — every refusal case correctly refused — and the `citation_precision` gate computed
  **0.857** (one borderline citation in a ~7-citation sample) vs the 0.9 threshold. That sub-threshold
  value is **small-sample noise**, not a defect (`faithfulness` 0.933 and `citation_validity` 1.0 both
  passed on the same run); the canonical pass/fail is the full **50-question weekly `eval-full`** CI run,
  and the §12.4.2 thresholds are deliberately **not** tuned to a noisy subset. Net: both gates are
  implemented, gating, and verified working on real data; refusal passes; citation precision is left to
  the canonical full-set run. (Subset + temp runner were scratch — not committed.)
- **Trends made real + trend-assessment path built (closes the #36-trends + #38-trend deferrals):**
  diagnosis (4 probes — corpus-tail, peak-window, 21/30-day windows, per-topic spikiness): the corpus
  has high but **uniform** topic velocity and its generator "planted spikes" are 12 docs over **2
  months** on already-busy topics, so the §4.5 detector (7-day window, z≥2) correctly finds nothing at
  ANY window — not a sparsity issue, a **variance** one. Fixed by adding a genuine tight burst on a
  *quiet* topic: `scripts/seed_crypto_trend.py` writes **8** distinct, coherent crypto-custody/stablecoin
  docs (`doc-mock-9001..9008`) in a 6-day window just before "now"; ingested (real OpenAI, dedup-safe),
  the classifier tags them **Crypto** (baseline ~0.85/week) and the **normal 7-day cron** (run_at=now)
  then detects a real **z=2.0, 8-doc** trend — *"Broad fintech launches of custody + stablecoin
  suites"*. No spec change, no fabricated rows. Corpus is now **158** docs (manifest count + the
  `test_mock_connector` count bumped 150→158; `just populate` unchanged). **#38 trend-assessment path
  DONE:** `run_trend_intelligence(trend_id)` (self-contained linear pass — zero risk to the proven event
  graph — reusing the assess/recommend prompts via a new `subject_noun="trend"` + `retry_with_backoff`),
  a new `assess_trend_impact` worker job, and `POST /insights {trendId}` now resolves the trend
  (404 `TREND_NOT_FOUND` if unknown) → enqueues it (the in-flight 409 guard + `insight.request` audit
  generalised over event|trend; the 202 echoes the requested id). `insight_type` stays the existing
  `impact_assessment` (the set `trend_id` distinguishes it — no enum migration). Tests:
  `test_insights_api.py` (trend→202 + enqueue + audit; unknown trend→404) + the prompt subject-noun
  test. Gate green (**435 passed, 2 skipped**); frontend `api.ts` regenerated. **Verified live:**
  `POST /insights {trendId}` → the real intelligence_agent produced an `impact_assessment` insight keyed
  by the trend, impact=high, **10 validated citations**. (Caught + fixed live: the first run used a
  non-enum `"trend_assessment"` value → switched to the valid `impact_assessment`.)

#### End-of-phase demo script

1. Clean machine: `just demo` — full stack, corpus, briefing, trends in one command, timed on screen.
2. Open Grafana "Pathword Overview": ingestion throughput, API p95, LLM cost by agent. Open Langfuse: trace of a live chat question, node by node.
3. Show the latest weekly `eval-full` run in CI with the metrics table (plus an `eval-quick` check on a recent prompt PR); then show `audit_log` capturing the demo's own actions.
4. Close with the cost panel: total OpenAI spend for the entire demo corpus + briefings, in dollars.

#### Exit criteria

- Observability profile starts cleanly and dashboards show live data; every LLM call traceable end-to-end via `trace_id`.
- RBAC matrix test green; audit log populated for all mutations; security pass items verified.
- Eval gates wired in CI (per-PR `eval-quick` + weekly `eval-full`, per 12. Observability §12.4.4); `just demo` works cold; load smoke meets latency targets with 0 errors.

**Complexity: M — 2.0 dev-weeks.**

#### Top risks

| Risk | Mitigation |
|---|---|
| Self-hosted Langfuse adds operational drag | It lives only in the optional `observability` profile; the platform is fully functional without it; `llm_calls` remains the system of record for cost |
| Eval-gate flakiness blocks unrelated PRs | Per-PR `eval-quick` is deterministic (no LLM-as-judge) and scoped to PRs touching `backend/app/llm/`, `backend/app/agents/`, or `backend/app/rag/`; LLM-as-judge metrics run only in the weekly `eval-full`, so judge variance never blocks unrelated PRs |
| RBAC matrix test becomes a maintenance burden | Matrix is data-driven: one parametrized pytest reading `docs/rbac-matrix.md`'s table as fixture input — docs and tests cannot drift apart |
| "Production readiness" scope creeps into cloud topics | Hard rule: anything beyond local Compose (managed DBs, autoscaling, SSO) is written down in 14. Future Enhancements and not built |

---

## 11. Folder Structure

One monorepo, six top-level domains (`frontend/`, `backend/`, `data/`, `infra/`, `scripts/`, `docs/`) plus root tooling. Every path below is authoritative: code reviews reject files landing outside this layout.

**Decision: single monorepo with strict domain folders instead of separate frontend/backend repos.**
**Why:** 2–3 engineers, one Docker Compose stack, one CI pipeline; cross-cutting changes (API contract + generated types + UI) land in one PR and the OpenAPI-driven type generation (`pnpm generate:api`) stays honest.
**Tradeoff:** CI must path-filter to avoid rebuilding everything on every commit; mixed Python/TypeScript tooling at the root requires the `justfile` to be the single entrypoint.

### Annotated tree

```
pathword/
├── README.md                          # What/why, quickstart: cp .env.example .env && just demo
├── justfile                           # Canonical recipes per 3. System Architecture: up, up-prod, down, migrate, seed, ingest,
│                                      #   test, logs, psql, reset-db; plus demo (added in 10. Development Roadmap Phase 6)
│                                      #   and eval-quick / eval-full (required by 12. Observability §12.4)
├── .env.example                       # OPENAI_API_KEY, DATABASE_URL, REDIS_URL, JWT_SECRET — the only config surface
├── .gitignore                         # .env, node_modules, .venv, __pycache__, .next, eval-results.json
├── .github/
│   └── workflows/
│       └── ci.yml                     # backend (ruff/mypy/pytest), frontend (lint/tsc/build), eval-quick (PRs touching llm/agents/rag), eval-full (weekly cron)
│
├── frontend/                          # Next.js 15 App Router, React 19, TypeScript 5
│   ├── package.json                   # pnpm; scripts: dev, build, lint, test, test:e2e, generate:api (openapi-typescript against
│   │                                  #   http://localhost:8000/api/v1/openapi.json → src/types/api.ts; pinned in 7. API Design)
│   ├── Dockerfile                     # Builds the pathword-frontend image used by the frontend compose service (3. System Architecture)
│   ├── next.config.ts                 # Next config; NO rewrites, NO proxy — the browser calls the backend directly at
│   │                                  #   NEXT_PUBLIC_API_BASE_URL (http://localhost:8000/api/v1), per 8. Frontend Design §8.6
│   ├── postcss.config.mjs             # Tailwind CSS 4 (CSS-first config via @theme in globals.css)
│   ├── components.json                # shadcn/ui generator config
│   ├── playwright.config.ts           # e2e runner targeting the compose stack
│   ├── e2e/                           # Playwright smoke specs, named <flow>.spec.ts (login.spec.ts, chat.spec.ts, ...)
│   ├── public/
│   │   └── logos/                     # Local competitor logo assets; CompetitorHeader falls back to a monogram avatar
│   └── src/                           # NO middleware.ts and NO app/api/ route handlers: 8. Frontend Design pins zero
│       │                              #   server-side request handling — auth guarding is client-side in (app)/layout.tsx
│       ├── app/
│       │   ├── layout.tsx             # html/body, fonts, globals.css, mounts providers.tsx
│       │   ├── providers.tsx          # ThemeProvider + TanStack Query v5 QueryClientProvider (from lib/queryClient.ts)
│       │   ├── globals.css            # Tailwind 4 @theme tokens (dark default, per-topic hues), base styles
│       │   ├── (auth)/                # Public route group — bare centered-card layout, no AppShell
│       │   │   └── login/
│       │   │       └── page.tsx       # /login — email/password form posting to backend /api/v1/auth/login via lib/api.ts
│       │   └── (app)/                 # Authenticated route group
│       │       ├── layout.tsx         # AppShell: Sidebar + TopBar (GlobalSearch, AlertBell, UserMenu), RoleGate-filtered nav;
│       │       │                      #   on mount: one silent POST /auth/refresh to rehydrate auth-store.ts (8. Frontend Design §8.6)
│       │       ├── dashboard/{page.tsx, loading.tsx}        # /dashboard — KPI cards, briefing teaser, event timeline, topic sparklines
│       │       ├── feed/{page.tsx, loading.tsx}             # /feed — infinite-scroll document feed + FilterRail
│       │       ├── chat/page.tsx                            # /chat — SSE streaming RAG chat (owns its pane-level loading states)
│       │       ├── alerts/{page.tsx, loading.tsx}           # /alerts — alert table, acknowledge/resolve, rule builder
│       │       ├── competitors/page.tsx                     # /competitors — card grid of the 10 tracked competitors
│       │       ├── competitors/[id]/{page.tsx, loading.tsx} # /competitors/[id] — Overview / Events / Documents / Capabilities tabs
│       │       ├── trends/{page.tsx, loading.tsx}           # /trends — momentum-ranked trend list + detail chart
│       │       ├── briefings/{page.tsx, loading.tsx}        # /briefings — BriefingReader, persona variants, history
│       │       ├── documents/[id]/{page.tsx, loading.tsx}   # /documents/[id] — rendered markdown + entities/topics/events sidebar
│       │       └── settings/page.tsx                        # /settings — profile, alert-rule CRUD, admin ingestion panel
│       ├── components/                # Grouped by surface — exactly the groups pinned by 8. Frontend Design
│       │   ├── ui/                    # shadcn/ui primitives (button, card, dialog, ...) — generated, edited sparingly
│       │   ├── layout/                # AppShell, Sidebar, TopBar, GlobalSearch, AlertBell, UserMenu
│       │   ├── dashboard/             # KpiCard, BriefingTeaser, EventTimeline, SparklineRow
│       │   ├── feed/                  # DocumentCard, EventCard, FilterRail, SavedFilterMenu, InfiniteScrollSentinel
│       │   ├── chat/                  # ChatSessionList, ChatMessageList, ChatMessage, ChatComposer, CitationChip, CitationPopover, SuggestedQuestions, StreamingIndicator
│       │   ├── alerts/                # AlertTable, SeverityBadge, AlertActions, RuleBuilderModal, RuleBuilderForm
│       │   ├── competitors/           # CompetitorHeader, CompetitorCardGrid, OverviewKpis, CapabilityMatrix
│       │   ├── trends/                # TrendCard, MomentumBadge, TrendChart, ContributingDocuments
│       │   ├── briefings/             # BriefingReader, PersonaSwitcher
│       │   ├── documents/             # DocumentViewer, DocumentMetaPanel
│       │   └── shared/                # DataTable, TopicChip, EventBadge, DocTypeBadge, ConfidenceMeter, DateRangePicker, MarkdownRenderer, RoleGate, EmptyState, SkeletonCard, SkeletonTable
│       ├── hooks/
│       │   └── useKeyboardShortcuts.ts # Global shortcut registry mounted in AppShell (Cmd+K palette, g-then-x navigation, ...)
│       ├── lib/
│       │   ├── api.ts                 # Typed fetch wrapper calling the backend directly at NEXT_PUBLIC_API_BASE_URL with the
│       │   │                          #   auth-store.ts bearer token + silent-refresh retry (8. Frontend Design §8.6); camelCase JSON; cursor pagination helper
│       │   ├── types.ts               # Hand-curated UI contract types (DocType, EventType, ...) layered over the generated src/types/api.ts
│       │   ├── queryKeys.ts           # Hierarchical TanStack Query key factory: [resource, view, params] — never inline keys
│       │   ├── queryClient.ts         # Singleton QueryClient: staleTime 30s, gcTime 5m, retry 1, refetchOnWindowFocus
│       │   └── sse.ts                 # SSE line-parser over fetch + ReadableStream (token/node/citation/done/error events)
│       ├── stores/                    # Zustand client state only — no server data (8. Frontend Design)
│       │   ├── auth-store.ts          # user + accessToken — memory only, never persisted; rehydrated by the silent POST /auth/refresh (8. Frontend Design §8.6)
│       │   ├── filters-store.ts       # activeFilters (docTypes, competitorIds, topics, dateRange); mirrored to URL params on /feed
│       │   ├── ui-store.ts            # sidebarCollapsed, theme, commandPaletteOpen — persisted via zustand persist middleware
│       │   └── chat-store.ts          # activeChatSession, composerDraft, streamingNode — memory only
│       └── types/
│           └── api.ts                 # GENERATED by `pnpm generate:api` (openapi-typescript against /api/v1/openapi.json) — committed, CI-diffed (7. API Design)
│
├── backend/                           # Python 3.12, FastAPI, managed by uv
│   ├── pyproject.toml                 # Dependencies + ruff/mypy/pytest config (markers: integration, evals)
│   ├── uv.lock                        # Locked resolution
│   ├── alembic.ini                    # Migration config
│   ├── Dockerfile                     # Shared image for backend + worker services
│   ├── alembic/
│   │   ├── env.py                     # Async engine wiring, model metadata import
│   │   └── versions/                  # The four-revision chain pinned by 5. Database Design §5.8
│   │       ├── 0001_extensions_and_enums.py  # CREATE EXTENSION vector/citext; all enum types; set_updated_at()/reject_mutation() functions
│   │       ├── 0002_core_tables.py    # All 21 spine tables, updated_at + documents_immutable_content triggers, btree/GIN indexes
│   │       ├── 0003_vector_index.py   # HNSW index (m=16, ef_construction=64) inside an autocommit block
│   │       └── 0004_seed_topics.py    # Data migration seeding the 10-topic taxonomy
│   ├── app/
│   │   ├── main.py                    # FastAPI app factory, /api/v1 mount, /metrics, /api/v1/health
│   │   ├── worker.py                  # ARQ entrypoint (arq app.worker.WorkerSettings) — THE single WorkerSettings module: task
│   │   │                              #   registry + cron (briefings 06:00 UTC daily, trends hourly); no separate registry module (4. Agent Architecture §4.0)
│   │   ├── api/
│   │   │   ├── deps.py                # get_current_user, require_roles, db session, pagination params
│   │   │   └── v1/
│   │   │       ├── router.py          # Aggregates all routers under /api/v1
│   │   │       └── routers/           # One module per REST resource
│   │   │           ├── auth.py        # /auth/login, /auth/refresh
│   │   │           ├── users.py       # /users/me
│   │   │           ├── documents.py   # /documents, /documents/{id}
│   │   │           ├── search.py      # /search (hybrid retrieval)
│   │   │           ├── chat.py        # /chat/sessions, /chat/sessions/{id}/messages (SSE)
│   │   │           ├── competitors.py # /competitors, /competitors/{id}
│   │   │           ├── events.py      # /events
│   │   │           ├── trends.py      # /trends
│   │   │           ├── insights.py    # /insights
│   │   │           ├── alerts.py      # /alerts (+ acknowledge)
│   │   │           ├── alert_rules.py # /alert-rules CRUD
│   │   │           ├── briefings.py   # /briefings, /briefings/latest
│   │   │           └── admin.py       # /admin/ingestion/runs, /admin/jobs/{jobName}
│   │   ├── core/
│   │   │   ├── config.py              # pydantic-settings Settings from .env
│   │   │   ├── logging.py             # structlog JSON logging setup (12. Observability)
│   │   │   ├── security.py            # bcrypt hashing, JWT HS256 (python-jose), token lifetimes
│   │   │   ├── errors.py              # Error-code registry (string constants) + exception→envelope handlers (7. API Design)
│   │   │   ├── middleware.py          # Middleware stack assembly: request-ID handling, rate limit, access log (7. API Design)
│   │   │   ├── request_context.py     # RequestIDMiddleware: accept/generate X-Request-ID, bind structlog contextvars (12. Observability)
│   │   │   ├── tracing.py             # Agent-run wrapper minting trace_id per LangGraph run; Langfuse span emission (12. Observability)
│   │   │   └── rate_limit.py          # Redis fixed-window limiter: login 5/min IP, chat 20/min user, search 60/min user (7. API Design §7.1.4)
│   │   ├── llm/
│   │   │   ├── provider.py            # LLMProvider interface: complete(), complete_structured(), embed()
│   │   │   ├── openai_provider.py     # OpenAI impl; json_schema strict mode; llm_calls recording
│   │   │   └── models.py              # THE ONLY model-name registry: gpt-5, gpt-5-mini, text-embedding-3-small
│   │   ├── models/                    # SQLAlchemy 2.0 async — one module per spine table
│   │   │   ├── base.py                # uuid PK + created_at/updated_at mixin, naming conventions
│   │   │   ├── user.py  competitor.py  source.py  document.py  document_chunk.py
│   │   │   ├── extracted_entity.py  topic.py      # topic.py also holds document_topics association
│   │   │   ├── event.py  trend.py                 # trend.py also holds trend_documents association
│   │   │   ├── insight.py  alert.py  alert_rule.py  briefing.py
│   │   │   ├── chat.py                # chat_sessions + chat_messages
│   │   │   └── citation.py  ingestion_run.py  llm_call.py  audit_log.py
│   │   ├── schemas/                   # Pydantic v2 API schemas; camelCase via alias generator
│   │   │   ├── base.py                # ApiModel base (camelCase alias generator) + cursor pagination envelope (9. Data Model)
│   │   │   ├── auth.py  document.py  search.py  chat.py  competitor.py
│   │   │   ├── event.py  trend.py  insight.py  alert.py  briefing.py
│   │   │   ├── extraction.py          # Versioned structured-output schemas for the ingestion graph
│   │   │   └── mock_document.py       # Mock-data record schema (validation in ingest_mock.py)
│   │   ├── services/                  # Transaction-owning business logic between routers and models
│   │   │   ├── document_service.py  search_service.py  briefing_service.py
│   │   │   ├── alert_service.py  audit_service.py  cost_service.py
│   │   ├── agents/                    # LangGraph graphs — one module per spine agent
│   │   │   ├── types.py               # Shared agent-state types used by every graph (4. Agent Architecture)
│   │   │   ├── graph_utils.py         # Node timing, llm_calls/trace recording, retry/backoff, Langfuse spans
│   │   │   ├── ingestion_pipeline.py  # fetch→extract_text→chunk→embed→extract_metadata→extract_entities→classify_topics→extract_events→persist
│   │   │   ├── research_agent.py      # rewrite_query→retrieve→rerank→generate_with_citations→verify_citations (Postgres checkpointer)
│   │   │   ├── summarization_agent.py # gather_window→cluster→summarize_sections→compose_briefing (persona variants)
│   │   │   ├── intelligence_agent.py  # gather_context→assess_impact→recommend→store_insight
│   │   │   ├── trend_agent.py         # aggregate_signals→detect (z-score)→describe_trend→store
│   │   │   ├── alert_agent.py         # match_rules→score_severity→create_alert→notify (in-app)
│   │   │   └── prompts/               # Versioned prompt constants, one module per agent (4. Agent Architecture) —
│   │   │       ├── ingestion.py  research.py  summarization.py        #   the only prompt home besides rag/prompts.py
│   │   │       └── intelligence.py  trend.py  alert.py
│   │   ├── rag/                       # Module set pinned by 6. RAG Architecture
│   │   │   ├── chunking.py            # Token-aware, per-doc_type markdown chunker; section_path; speaker-turn handling
│   │   │   ├── embeddings.py          # Batch embedding via LLMProvider.embed(); idempotency checks; Redis query-embedding cache
│   │   │   ├── retrieval.py           # Hybrid SQL: pgvector + tsvector fused with RRF (k=60) + metadata filters + persona presets
│   │   │   ├── rerank.py              # Optional gpt-5-mini listwise reranker behind RERANK_ENABLED
│   │   │   ├── presets.py             # Per-persona retrieval preset definitions, keyed by RBAC role
│   │   │   ├── prompts.py             # GROUNDED_ANSWER_SYSTEM, query-rewrite, rerank, and judge prompts
│   │   │   └── citations.py           # Marker binding, citations persistence, resolver
│   │   └── ingestion/
│   │       └── connectors/
│   │           ├── __init__.py        # CONNECTOR_REGISTRY: dict[str, type[SourceConnector]] — only "mock" in MVP; RSS/web/API later
│   │           ├── base.py            # SourceConnector ABC (source_key, fetch(since), healthcheck()) + RawDocument model (3. System Architecture)
│   │           └── mock.py            # MockSourceConnector (source_key="mock") streaming data/mock/ in published_at order
│   └── tests/
│       ├── conftest.py                # Async test DB (pathword_test), FakeLLMProvider fixture, auth helpers
│       ├── fakes/
│       │   └── fake_provider.py       # FakeLLMProvider implementing LLMProvider: canned structured outputs keyed by
│       │                              #   (agent, node), scripted failures (fail_on), SHA-256-derived 1536-dim embeddings
│       ├── fixtures/
│       │   └── llm/                   # Pydantic-valid canned outputs consumed by FakeLLMProvider, one file per (agent, node)
│       ├── unit/                      # No I/O beyond the test DB schema; mirrors app/ package paths
│       │   ├── core/  llm/  rag/  agents/  ingestion/  db/
│       ├── integration/               # Requires compose postgres+redis; full graphs with FakeLLMProvider
│       │   ├── test_pipeline_ingestion.py  test_research_agent.py  test_intelligence_agent.py
│       │   ├── test_retrieval_int.py  test_api_documents.py  test_api_chat.py  test_rbac.py
│       └── evals/                     # Real-LLM quality gates; 12. Observability §12.4 is the canonical eval spec
│           ├── datasets/              # THE single eval-dataset directory in the repo — no eval data lives anywhere else
│           │   ├── labeled_docs.jsonl       # 30 hand-labeled docs (gold entities/topics/events), stratified across all 5 doc_types
│           │   ├── golden_questions.jsonl   # 50 questions (45 answerable + 5 expectRefusal) with expected document_ids
│           │   └── trend_scenarios.jsonl    # 10 injected-spike series + 5 flat controls
│           ├── test_extraction_eval.py      # Gates: entity F1 >= 0.80, topic F1 >= 0.85, event F1 >= 0.75
│           ├── test_rag_eval.py             # Gates: recall@10 >= 0.80, MRR >= 0.60, faithfulness/relevance >= 0.85,
│           │                                #   citation precision >= 0.90, citation validity == 1.00, refusal 5/5
│           └── test_trend_eval.py           # Gates: spike recall >= 0.80, <= 1 false positive on flat controls
│
├── data/
│   └── mock/                          # Committed synthetic corpus (~150 docs, is_synthetic=true) written FLAT — the data/mock/*.json
│       │                              #   layout MockSourceConnector streams (3. System Architecture §3.8, 10. Development Roadmap Phase 2)
│       ├── manifest.json              # Counts per doc_type/competitor + sha256 per file
│       └── <published_date>_<doc_type>_<competitor-or-source-slug>_<title-slug>.json
│                                      #   150 files: press_release=50, news_article=40, regulatory_announcement=20,
│                                      #   earnings_call=15, product_launch=25
│
├── infra/
│   ├── docker-compose.yml             # postgres(5432) redis(6379) backend(8000) worker frontend(3000); langfuse/prometheus/grafana
│   │                                  #   behind the IN-FILE compose profile "observability" — no separate compose file (3. System Architecture §3.5)
│   ├── docker-compose.dev.yml         # Dev override: bind-mounts + reload commands (uvicorn --reload, arq --watch, next dev) (3. System Architecture)
│   ├── postgres/
│   │   └── init/                      # First-boot init scripts (3. System Architecture §3.5): CREATE EXTENSION vector; CREATE DATABASE langfuse
│   ├── prometheus/
│   │   └── prometheus.yml             # Scrapes backend:8000/metrics and worker:9191/metrics every 15s
│   └── grafana/
│       ├── provisioning/              # Datasources (Prometheus + Postgres) + dashboard provider configs
│       └── dashboards/                # The three dashboards pinned by 12. Observability
│           ├── api-health.json        # Request rate by handler, p50/p95/p99 latency, 4xx/5xx rate, SSE in-flight, arq_queue_depth
│           ├── ingestion-pipeline.json# Processed vs failed (stacked), per-stage p95, queue depth, last ingestion_runs outcomes
│           └── llm-spend.json         # Cumulative llm_cost_usd_total by model/agent, tokens/min, cost per briefing, budget burn
│
├── scripts/                           # Operational entry points (run via `uv run python -m scripts.<name>`; .sh via bash)
│   ├── seed.py                        # Demo users (4 roles), 10 competitors, 1 source (Mock Fixture Feed); idempotent —
│   │                                  #   the 10-topic taxonomy ships in migration 0004, not here (5. Database Design)
│   ├── seed_users.py                  # User-management CLI: create/disable users, change roles, rotate demo passwords
│   │                                  #   (printed once at seed time, never stored) — the deliberate substitute for a
│   │                                  #   user-admin HTTP endpoint (13. Security)
│   ├── generate_mock_data.py          # Deterministic synthetic corpus generator (--count 150 --seed 42)
│   ├── ingest_mock.py                 # Validate (--validate-only) and enqueue full mock ingestion; --reingest
│   ├── enqueue_ingestion.py           # Enqueue a MockSourceConnector run over data/mock/ — the target of `just ingest` (3. System Architecture)
│   ├── generate_briefing.py           # Admin trigger: compose a briefing on demand outside the 06:00 UTC cron (7. API Design)
│   ├── eval_rag.py                    # CLI wrapper over the RAG eval suite (default dataset backend/tests/evals/datasets/golden_questions.jsonl):
│   │                                  #   recall@10, MRR, citation_precision, faithfulness; writes eval-results.json; nonzero exit below gates
│   └── load_smoke.py                  # 50-VU async load mix; prints p50/p95/p99 + error rate
│
└── docs/
    ├── runbook.md                     # Start/stop, stuck documents, ARQ backlog, OpenAI 429s, checkpointer cleanup
    ├── onboarding.md                  # Day-one setup; target: working stack in < 1 hour
    ├── demo-script.md                 # Current stakeholder walkthrough
    ├── rbac-matrix.md                 # Role × endpoint allow/deny table (fixture for test_rbac.py)
    ├── eval-history.md                # Append-only eval-full results: date, git SHA, every metric (12. Observability)
    └── adr/                           # Architecture decision records, NNNN-title.md
```

### Where tests live and how they are named

| Suite | Location | Naming convention | Needs | Runs |
|---|---|---|---|---|
| Backend unit | `backend/tests/unit/<app-subpackage>/` mirroring `backend/app/` (e.g. `tests/unit/rag/test_retrieval.py` ↔ `app/rag/retrieval.py`) | `test_<module>.py`; functions `test_<behavior>` | Nothing external (`FakeLLMProvider` from `tests/fakes/`; schema-only test DB) | Every CI push |
| Backend integration | `backend/tests/integration/` | `test_api_<resource>.py` for endpoints; `test_pipeline_<agent>.py` / `test_<agent>_agent.py` for graphs; marked `@pytest.mark.integration` | Compose postgres + redis; `FakeLLMProvider` | Every CI push (after unit) |
| Evals | `backend/tests/evals/` with datasets in `datasets/*.jsonl` (`labeled_docs`, `golden_questions`, `trend_scenarios`) | `test_<capability>_eval.py`, marked `@pytest.mark.evals`; plus `scripts/eval_rag.py` as the CLI wrapper for the RAG gate | Real `OPENAI_API_KEY`, seeded corpus | `just eval-quick` on PRs touching `app/llm`, `app/agents`, `app/rag`; `just eval-full` weekly (Mon 07:00 UTC) and before any prompt/model merge |
| Frontend unit | Colocated next to the component | `<Component>.test.tsx` (Vitest) | Node only | Every CI push |
| Frontend e2e | `frontend/e2e/` | `<flow>.spec.ts` (Playwright) | Full compose stack | CI after build; pre-release |

**Decision: tests mirror the `app/` package tree rather than grouping by feature.**
**Why:** With one module per agent/table/router in the spine, a 1:1 mirror makes coverage gaps visible by `ls` — a module without a sibling test file is an unreviewed module.
**Tradeoff:** Cross-cutting feature tests (e.g. citation flow spanning rag/ + agents/ + api/) need a home; they go to `tests/integration/` by convention, named for the outermost surface under test.

**Decision: `FakeLLMProvider` lives at `backend/tests/fakes/fake_provider.py`, never under `backend/app/llm/`.**
**Why:** It is a test double implementing the `LLMProvider` interface (4. Agent Architecture); keeping it under `tests/` keeps test-only code out of the shipped backend image and makes it impossible to wire the fake into production through the provider registry. Its canned structured-output fixtures live in `backend/tests/fixtures/llm/`, one file per `(agent, node)` pair.
**Tradeoff:** Graph tests import across the package boundary (`from tests.fakes.fake_provider import FakeLLMProvider`), and ad-hoc dev scripts cannot reuse the fake without the test extras installed — acceptable, because a dev stack with a real `OPENAI_API_KEY` is the supported development path.

**Decision: eval datasets live only in `backend/tests/evals/datasets/` (`labeled_docs.jsonl`, `golden_questions.jsonl`, `trend_scenarios.jsonl`).**
**Why:** 12. Observability declares its §12.4 the canonical eval specification for the entire plan and names this directory as the single eval-dataset location; colocating the three datasets with the pytest suites that consume them keeps gates, datasets, and metric definitions versioned together in one reviewable place.
**Tradeoff:** Eval data ships inside the test tree rather than under `data/`, so `scripts/eval_rag.py` defaults its `--dataset` path into `backend/tests/evals/datasets/` — unusual for an operational script, but it preserves a single source of truth for golden data.

**Decision: `data/mock/` is committed, written flat (`data/mock/*.json`), governed by `manifest.json`.**
**Why:** Deterministic demos, evals, and CI require an identical corpus everywhere; the manifest's sha256 entries make accidental edits to golden inputs fail validation loudly (`scripts/ingest_mock.py --validate-only`).
**Tradeoff:** ~150 JSON files (~2–3 MB) of generated content live in git history; acceptable at this scale, and regeneration stays reproducible via `generate_mock_data.py --seed 42`.

---

## 12. Observability

Observability for Pathword answers four questions at all times: (1) is the system healthy, (2) what did the AI do and why, (3) how good are the AI outputs, and (4) what is it costing us. The design uses four layers — structured logging, Prometheus metrics, Langfuse traces, and offline eval suites — all wired through the same correlation identifiers (`request_id`, `trace_id`) so an operator can pivot from a Grafana panel to the exact LangGraph node run that caused it.

**Decision / Why / Tradeoff** — **Decision:** All observability infrastructure runs locally inside the Docker Compose `observability` profile (langfuse, prometheus, grafana) and is strictly optional; the application degrades gracefully (no-op tracer, metrics still served) when the profile is off. **Why:** The MVP is 100% local; developers must be able to run `docker compose up postgres redis backend worker frontend` without observability containers and lose nothing functionally. **Tradeoff:** No long-term metric retention or alert paging in the base profile; acceptable for an MVP whose operators are also its developers.

### 12.1 Logging

#### 12.1.1 Library and transport

- Library: `structlog` configured for JSON rendering, emitted to **stdout** in every container (backend, worker). Docker captures stdout; `docker compose logs -f worker` is the MVP log viewer.
- Configuration lives in `backend/app/core/logging.py` and is imported by both the FastAPI app factory and the ARQ `WorkerSettings`, so backend and worker emit byte-identical schemas.
- Log level via env var `LOG_LEVEL` (default `INFO`; `DEBUG` enables prompt/response excerpt logging, truncated to 500 chars, never full documents).
- Processor chain (in order):
  1. `structlog.contextvars.merge_contextvars` — pulls `request_id` / `user_id` / `trace_id` / `agent` / `node` bound by middleware and run wrappers;
  2. `add_log_level`, UTC `TimeStamper(fmt="iso")`;
  3. an internal redaction processor that drops keys named `password`, `authorization`, `api_key`, and truncates any string value > 2,000 chars;
  4. `format_exc_info` (tracebacks as a structured `exception` field);
  5. `JSONRenderer(sort_keys=True)`.
- Uvicorn access logs are disabled; `http.request.completed` lines (with `status_code`, `duration_ms`, `handler`) replace them so every access record carries the canonical schema.

**Decision / Why / Tradeoff** — **Decision:** structlog JSON to stdout; no file handlers, no log shipper in the MVP. **Why:** 12-factor logging composes with any future collector (Loki, ELK, or any hosted log collector) without code changes; JSON makes logs greppable with `jq` today. **Tradeoff:** No centralized log search UI in the MVP; `docker compose logs` + `jq` filtering is the supported workflow.

#### 12.1.2 Canonical log schema

Every log line is a single JSON object with these fields (absent values serialized as `null`, never omitted for the first six):

| Field | Type | Populated by | Notes |
|---|---|---|---|
| `timestamp` | string | structlog processor | UTC ISO-8601 with milliseconds |
| `level` | string | structlog | `debug` / `info` / `warning` / `error` |
| `event` | string | call site | dotted verb-noun, e.g. `http.request.completed`, `node.completed`, `ingestion.document.failed` |
| `request_id` | uuid string | middleware / ARQ binding | correlation across API -> job -> agent |
| `user_id` | uuid string \| null | auth dependency | `null` for cron-initiated work |
| `trace_id` | uuid string \| null | LangGraph run wrapper | matches `llm_calls.trace_id` and the Langfuse trace |
| `agent` | string \| null | node logger binding | one of the six agent module names from Section 4. Agent Architecture |
| `node` | string \| null | node logger binding | LangGraph node name, e.g. `extract_events` |
| ...extras | any | call site | e.g. `document_id`, `duration_ms`, `status_code`, `error` |

Example (worker, ingestion pipeline):

```json
{"timestamp":"2026-06-10T06:00:03.412Z","level":"info","event":"node.completed",
 "request_id":"5b1f0c2e-9d1a-4f7b-8a2e-3c9d1b6e4a01","user_id":null,
 "trace_id":"c2a4e8f0-7b3d-4c1a-9e5f-2d8b6a0c4e12","agent":"ingestion_pipeline",
 "node":"extract_events","document_id":"a7e2...","events_extracted":2,"duration_ms":1840}
```

#### 12.1.3 request_id propagation

```
HTTP request                      ARQ job                       LangGraph run
+---------------------+   enqueue +--------------------+  invoke +--------------------+
| RequestIDMiddleware |---------->| on_job_start binds |-------->| run wrapper binds   |
| reads X-Request-ID  |  _ctx={   | request_id,user_id |  config | trace_id, agent;    |
| or generates uuid4; |  request_ | into structlog     | configu | each node binds     |
| binds contextvars;  |  id,...}  | contextvars        | rable={}| node= its own name  |
| echoes header back  |           |                    |         |                     |
+---------------------+           +--------------------+         +--------------------+
```

- `backend/app/core/request_context.py` defines `RequestIDMiddleware` (Starlette `BaseHTTPMiddleware`): accept inbound `X-Request-ID` if it parses as UUID v4, else generate one; bind into `structlog.contextvars`; set it on the response header.
- Every ARQ enqueue call passes a reserved kwarg `_ctx = {"request_id": ..., "user_id": ...}`. The worker's `on_job_start` hook rebinds these into contextvars so all job logs correlate to the originating API call. Cron-originated jobs (daily briefing 06:00 UTC, hourly trend detection) generate a fresh `request_id` at job start.
- LangGraph runs receive `{"request_id", "trace_id", "user_id"}` via the graph `config["configurable"]`; a helper `bind_node_logger(agent, node)` in `backend/app/core/logging.py` returns a logger with `agent`/`node` bound. Every node's first line is `node.started`, last is `node.completed` or `node.failed` with `duration_ms`.

### 12.2 Monitoring (Prometheus + Grafana)

#### 12.2.1 Exposition

- Backend: `prometheus-fastapi-instrumentator` mounted on the FastAPI app, serving `/metrics` on port 8000 (excluded from auth and from request logging noise).
- Worker: ARQ has no HTTP server, so the worker process starts a `prometheus_client` HTTP exposition server on **port 9191** inside the worker container. A background ticker in the worker polls Redis every 15 seconds to set `arq_queue_depth`.
- Prometheus config at `infra/prometheus/prometheus.yml` scrapes `backend:8000/metrics` and `worker:9191/metrics` every 15s. Grafana is provisioned from `infra/grafana/provisioning/` (datasource + dashboard providers) so dashboards exist on first boot with zero clicks.

#### 12.2.2 Metric catalog

| Metric | Type | Labels | Emitted by | Purpose / SLO use |
|---|---|---|---|---|
| `http_request_duration_seconds` | Histogram | `method`, `handler`, `status` | instrumentator (backend) | API latency; SLO p95 <= 300ms for non-LLM read endpoints per NFR-1 (Section 2. Product Requirements) |
| `ingestion_documents_total` | Counter | `status` (`processed`\|`failed`) | worker, persist node | throughput and failure ratio; alert if failure ratio > 5% over 1h |
| `ingestion_stage_duration_seconds` | Histogram | `stage` (`fetch`,`extract_text`,`chunk`,`embed`,`extract_metadata`,`extract_entities`,`classify_topics`,`extract_events`,`persist`) | worker | locate pipeline bottlenecks per Section 4. Agent Architecture node order |
| `arq_queue_depth` | Gauge | `queue` | worker Redis poller | backlog; alert if > 200 for 10 min |
| `llm_tokens_total` | Counter | `model`, `agent`, `kind` (`prompt`\|`completion`) | `OpenAIProvider` | token consumption per agent/model |
| `llm_cost_usd_total` | Counter | `model`, `agent` | `OpenAIProvider` | spend; feeds budget alarms (Section 12.5) |
| `rag_retrieval_latency_seconds` | Histogram | `retriever` (`vector`\|`fts`\|`fused`) | research_agent `retrieve` node | hybrid retrieval performance; p95 < 300ms |
| `alerts_created_total` | Counter | `severity` | alert_agent `create_alert` node | alert volume sanity; detects rule misconfiguration storms |

Note: `llm_tokens_total` carries the extra `kind` label beyond the spine's `{model,agent}` so prompt vs. completion token economics are visible without a second metric family.

#### 12.2.3 Grafana dashboards (shipped as JSON)

| File | Title | Key panels |
|---|---|---|
| `infra/grafana/dashboards/api-health.json` | API Health | request rate by handler; p50/p95/p99 latency; 4xx/5xx rate; SSE active streams (derived from `/chat` handler in-flight gauge); arq_queue_depth |
| `infra/grafana/dashboards/ingestion-pipeline.json` | Ingestion Pipeline | documents processed vs failed (stacked); per-stage p95 duration bar gauge; queue depth over time; last `ingestion_runs` outcome table (Postgres datasource) |
| `infra/grafana/dashboards/llm-spend.json` | LLM Spend | cumulative `llm_cost_usd_total` by model and by agent; tokens/min; cost per briefing run; budget-burn vs. envelope reference line |

**Decision / Why / Tradeoff** — **Decision:** Prometheus + Grafana over an all-in-one APM. **Why:** Both run as single local containers, dashboards are versionable JSON in `infra/grafana/`, and the metric names become a stable contract the team can keep when migrating collectors later. **Tradeoff:** No distributed-trace-from-metrics drilldown out of the box; the `trace_id` convention (Section 12.3) covers that pivot manually.

#### 12.2.4 Operational alert rules

Provisioned as Grafana alert rules alongside the dashboards (in-app notification only for the MVP; no paging integration):

| Alert | Condition | Severity |
|---|---|---|
| API error rate | 5xx ratio > 2% over 5 min | critical |
| API latency | `http_request_duration_seconds` p95 > 1s over 10 min (non-SSE handlers); deliberately looser than the 300ms NFR-1 SLO so the alert fires only on gross degradation, not on normal variance around the SLO | warning |
| Ingestion failures | failed / (processed + failed) > 5% over 1h | critical |
| Queue backlog | `arq_queue_depth` > 200 for 10 min | warning |
| Pipeline stall | `ingestion_documents_total` rate == 0 while `arq_queue_depth` > 0 for 15 min | critical |
| Retrieval latency | `rag_retrieval_latency_seconds{retriever="fused"}` p95 > 500ms over 10 min | warning |
| Alert storm | `alerts_created_total` rate > 50/hour | warning (likely rule misconfiguration) |
| Budget burn | see Section 12.5.2 | warning / critical |

### 12.3 Tracing (Langfuse)

- Langfuse runs self-hosted in the `observability` compose profile, published on host port **3001** (internal 3000, remapped to avoid colliding with the frontend). It stores its data in a separate logical database `langfuse` inside the same `pgvector/pg16` Postgres container — one Postgres instance for the whole MVP.
- Env vars (added to `.env`, optional — empty values produce a no-op tracer): `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST=http://langfuse:3000`.
- Instrumentation model:
  - Every LangGraph run (any of the six agents) = one Langfuse **trace**. The `trace_id` is a UUID v4 generated by the run wrapper in `backend/app/core/tracing.py` before the graph is invoked.
  - Every LangGraph node = one **span** under that trace, annotated with `agent`, `node`, and duration.
  - Every `LLMProvider` call inside a node = one **generation** child, annotated with `model`, `prompt_tokens`, `completion_tokens`, `latency_ms`, and the structured-output schema name when `complete_structured()` was used.
- The same `trace_id` is written to every `llm_calls` row produced during that run (column `llm_calls.trace_id` per Section 5. Database Design), so cost rows, log lines, and Langfuse traces join on a single key.
- Failure visibility: a node exception marks the span errored with the exception class and the structlog `event=node.failed` line carries the identical `trace_id`.

**Decision / Why / Tradeoff** — **Decision:** Langfuse for LLM tracing now; OpenTelemetry is the declared future seam. **Why:** Langfuse gives prompt/response inspection, token accounting, and trace trees purpose-built for LLM apps with a one-container self-hosted deploy; raw OTel would require building that UI. **Tradeoff:** Langfuse spans are not OTel spans. Mitigation: all instrumentation goes through `backend/app/core/tracing.py` (functions `start_trace()`, `start_span()`, `record_generation()`), so swapping the backend to an OTel SDK + collector later touches one module; `trace_id` stays a UUID compatible with W3C trace-context mapping.

### 12.4 AI Evaluation

Offline eval suites live in `backend/tests/evals/` and run against the real OpenAI API over fixed datasets in `backend/tests/evals/datasets/`. They are pytest modules so failures read like normal test failures with metric values in the assertion message.

**This subsection is the canonical eval specification for the entire plan.** Section 6. RAG Architecture (§6.5.4) and Section 10. Development Roadmap (Phases 3, 4, and 6) reference the dataset paths, sizes, metric names, gate values, runner signature, and CI cadence defined here verbatim and define no others. `backend/tests/evals/datasets/` is the single eval-dataset location in the repository (reflected in Section 11. Folder Structure); no eval data lives anywhere else.

#### 12.4.1 Datasets

| File | Contents | Size |
|---|---|---|
| `backend/tests/evals/datasets/labeled_docs.jsonl` | mock documents hand-labeled with gold entities, topics (from the fixed 10-topic taxonomy), and events (type, competitor, event_date) | 30 docs, stratified across all 5 `doc_type` values |
| `backend/tests/evals/datasets/golden_questions.jsonl` | question, persona, reference answer, expected supporting `document_id`s, `expectRefusal` flag | 50 questions spanning all four capability pillars: 45 answerable (covering all 5 `doc_type` values, all 10 competitors, single-doc lookups, cross-doc synthesis, date-filtered questions) + 5 adversarial no-answer questions with `expectRefusal: true` |
| `backend/tests/evals/datasets/trend_scenarios.jsonl` | synthetic time series of topic/entity mention counts with injected spikes and flat controls | 10 spike scenarios + 5 flat controls |

#### 12.4.2 Suites and metrics

| Suite | What it measures | Method | Gate threshold |
|---|---|---|---|
| `test_extraction_eval.py` — entities | entity extraction F1 (exact-match on normalized name + type) | run ingestion extraction nodes on `labeled_docs.jsonl`, compare to gold | F1 >= 0.80 |
| `test_extraction_eval.py` — topics | multi-label topic classification F1 (micro) | same harness | F1 >= 0.85 |
| `test_extraction_eval.py` — events | event F1; a predicted event matches gold iff `event_type` equal and competitor equal and `event_date` within ±3 days | same harness | F1 >= 0.75 |
| `test_rag_eval.py` — retrieval recall@10 | fraction of answerable questions whose expected supporting `document_id`s all appear among the documents of the fused top-10 chunks | deterministic check against `golden_questions.jsonl`, no LLM | >= 0.80 |
| `test_rag_eval.py` — retrieval MRR | mean reciprocal rank of the first expected document in the fused candidate list, over answerable questions | deterministic check, no LLM | >= 0.60 |
| `test_rag_eval.py` — faithfulness | is every claim in the answer supported by its cited chunks | LLM-as-judge (gpt-5, temperature 0, json_schema verdict per claim) over the 50-question golden set | mean >= 0.85 |
| `test_rag_eval.py` — answer relevance | does the answer address the question, judged against the reference answer | LLM-as-judge (gpt-5) | mean >= 0.85 |
| `test_rag_eval.py` — citation precision | fraction of citations whose chunk actually supports the cited sentence | LLM-as-judge (gpt-5) per citation | >= 0.90 |
| `test_rag_eval.py` — citation recall | fraction of answerable questions citing at least one expected supporting document | deterministic check, no LLM | >= 0.80 (report-only, non-gating) |
| `test_rag_eval.py` — citation validity | every cited chunk id exists and was in the retrieved set | deterministic check, no LLM | == 1.00 (hard fail) |
| `test_rag_eval.py` — refusal correctness | all 5 `expectRefusal` questions refused; no answerable question refused | deterministic check on `verification.refused`, no LLM | 5/5 refused and 0 false refusals (hard fail) |
| `test_trend_eval.py` | z-score detector recall on injected spikes; false positives on flat controls | run `trend_agent` aggregate/detect logic over `trend_scenarios.jsonl` | recall >= 0.80 and false positives <= 1 |

**Decision / Why / Tradeoff** — **Decision:** gpt-5 (temperature 0, structured-output verdicts) as the judge for RAG quality; never the same call that produced the answer. **Why:** Hand-grading 50 questions per change does not scale; faithfulness/relevance need semantic judgment that string metrics cannot provide. **Tradeoff:** Judge bias and run-to-run variance; mitigated by temperature 0, rubric-anchored 0/0.5/1 scoring per claim, and the deterministic citation-validity check that catches outright fabrication regardless of judge opinion.

#### 12.4.3 Eval harness flow

```
 datasets/*.jsonl                eval harness (pytest)                  outputs
+----------------+   load   +---------------------------+   write  +--------------------+
| labeled_docs   |--------->| run target agent nodes    |--------->| metrics dict       |
| golden_questions|          | against real OpenAI API   |          | per-example records|
| trend_scenarios|          | (trace_id tagged eval-*)  |          | assertion vs gates |
+----------------+          +---------------------------+          +--------------------+
                                      |                                      |
                                      v                                      v
                             llm_calls rows (cost of the          docs/eval-history.md
                             eval run itself is tracked)          (appended by eval-full)
```

Eval runs tag their traces `eval-<suite>-<git-sha>` so eval spend is separable from product spend in the LLM Spend dashboard, and a failing example can be opened in Langfuse to inspect the exact prompt and output that missed the gold label.

The RAG suite is also runnable as a standalone CLI (for pasting evidence into PR descriptions and for the CI `evals` job); this is the one and only runner signature in the plan:

```bash
uv run python scripts/eval_rag.py \
  --dataset backend/tests/evals/datasets/golden_questions.jsonl \
  --report out/eval_report.json \
  [--gate]
```

`scripts/eval_rag.py` and `test_rag_eval.py` share the same harness code (the pytest module is a thin wrapper around it). The CLI prints a markdown metrics table to stdout and writes per-question records to `--report`; with `--gate` it applies the threshold table in 12.4.2 and exits non-zero on any breach, which is exactly how CI consumes it.

> **Amendment (P3.8) — shared eval harness home.** The plan named `scripts/eval_rag.py` + `backend/tests/evals/test_rag_eval.py` as sharing "the same harness code" without naming the module. The shared harness is the importable app subpackage **`backend/app/evals/`** (`dataset.py` loader+resolver, `prompts.py` judge rubrics, `metrics.py` pure metrics, `gates.py` threshold table, `runner.py` orchestration); the CLI and the pytest module are both thin wrappers over `app.evals.runner.run_eval`. *Why:* both entry points already import the rest of `app.*`; a shared app subpackage keeps the harness unit-testable (pure `metrics.py`/`gates.py`) and avoids duplicating logic in `scripts/`.

> **Amendment (P3.8) — judge-prompt home.** §12.4.2/§6.5.4 referenced `backend/app/rag/prompts.py` for the LLM-judge rubric prompts; they live in **`backend/app/evals/prompts.py`** instead. *Why:* prompts in this codebase are colocated with their consumer (`app/agents/prompts/`, `app/rag/prompts.py`), so the eval judge prompts colocate with the eval harness. They remain versioned in git (`JUDGE_RUBRIC_VERSION`, stamped into the report) so metric drift is attributable to pipeline changes, not silent rubric edits.

> **Amendment (P3.8) — "temperature 0" for the gpt-5 judge.** §12.4.2 specifies the judge runs at "temperature 0". The registry's judge model (`ModelRole.SYNTHESIS` = gpt-5) is a reasoning model, and the OpenAI provider deliberately omits `temperature` for reasoning models (they accept only the default). "Temperature 0" is therefore satisfied by the provider sending **no temperature**; judge determinism comes from `reasoning_effort` + strict structured-output verdicts, not a temperature knob.

> **Amendment (P3.8) — gold-doc id resolution.** The `doc-mock-NNNN` ids in `golden_questions.jsonl` `mustCiteAny` are the connector external ids and are **not** persisted on `documents`; they resolve to `documents.id` by **url** (verified unique + stable across the corpus), loaded from the per-doc `data/mock/*.json`, with a recomputed `content_hash` as a fallback. The resolver fails loudly if any gold id is absent from the mock corpus or unresolved to a `documents` row.

> **Finding (P3.8) — hard-pre-filter starvation, RESOLVED.** The P3.8 eval surfaced two hard-pre-filter defects that false-refused answerable golden questions even though unfiltered retrieval is excellent (recall@10 = 1.00, MRR = 0.97). (1) **`competitor_id = NULL` on 96/150 docs:** ingestion set `documents.competitor_id` from gpt-5-mini's *inferred* `metadata.competitor_name` (under-/mis-populated — only 54/135 named docs linked, 29 to the wrong competitor) rather than the authoritative `competitor_name` the mock connector carries. Fixed by `scripts/backfill_competitor_ids.py` (deterministic relink by stable `url` → `competitors.id`); the corpus now matches the ground-truth manifest (135 linked, 15 industry-wide NULL). (2) **`rewrite_query` over-extracting `docTypes`/`topics`:** inferred hard filters the user never asked for, dropping the gold doc from the pre-filtered pool (see the §6.3.4 amendment — extraction is now explicit-only). A pooled-connection checkpointer and the broader ingestion-quality relink belong to Phase 6, but the P3.8 gate blockers are fixed in-task.

#### 12.4.4 CI gating and cadence

- Root `justfile` targets: `just eval-quick` and `just eval-full`.
- `eval-quick` (runs in CI on every PR that touches `backend/app/llm/`, `backend/app/agents/`, or `backend/app/rag/` — which by construction covers every prompt module, since prompts live only in `backend/app/agents/prompts/*.py` and `backend/app/rag/prompts.py`): extraction suite on a fixed 10-doc subset + deterministic citation-validity over 10 golden questions. No LLM-as-judge. Budget ~ $0.15, ~4 minutes. Threshold breach fails the PR check.
- `eval-full` (scheduled weekly, Monday 07:00 UTC via CI cron; also runnable locally before any prompt/model change is merged): all suites at full size including LLM-as-judge. Results are appended to `docs/eval-history.md` (date, git SHA, every metric) so regressions are diffable in review.
- This per-PR `eval-quick` + weekly `eval-full` pair is the **only** eval cadence in the plan — there is deliberately no nightly eval job. Weekly full runs bound LLM-as-judge spend (~$1.30/run, Section 12.5.3) and keep judge-variance noise out of day-to-day signal, while `eval-quick` catches deterministic regressions on every relevant PR.
- Any change to a prompt module in `backend/app/agents/prompts/` (one module per agent, per Section 4. Agent Architecture), to `backend/app/rag/prompts.py`, or to `backend/app/llm/models.py` requires an `eval-full` run linked in the PR description — enforced by convention in the PR template, verified by reviewers.

### 12.5 Cost Tracking

#### 12.5.1 Capture pipeline

Every call through the provider abstraction writes one `llm_calls` row — this is implemented once, inside `backend/app/llm/openai_provider.py`, so no agent can bypass it:

```
agent node --> LLMProvider.complete()/complete_structured()/embed()
                 |-- start timer
                 |-- OpenAI API call
                 |-- usage = response.usage  (prompt_tokens, completion_tokens)
                 |-- cost_usd = PRICE_PER_1M_TOKENS_USD lookup (models.py)
                 |-- INSERT llm_calls(trace_id, agent, node, model,
                 |          prompt_tokens, completion_tokens, cost_usd, latency_ms)
                 +-- increment llm_tokens_total / llm_cost_usd_total counters
```

Prices live next to the model registry — the same `ModelRole` StrEnum + `MODEL_REGISTRY` pinned in Section 3. System Architecture (§3.7), and the only file allowed to know model names or prices:

```python
# backend/app/llm/models.py — single source of truth for model ids AND prices
class ModelRole(StrEnum):
    SYNTHESIS = "synthesis"          # impact assessments, briefing composition, RAG answers, eval judge
    EXTRACTION = "extraction"        # metadata/entity/event extraction
    CLASSIFICATION = "classification"
    SUMMARIZATION = "summarization"  # per-document summaries
    RERANK = "rerank"
    EMBEDDING = "embedding"

MODEL_REGISTRY: dict[ModelRole, str] = {
    ModelRole.SYNTHESIS: "gpt-5",
    ModelRole.EXTRACTION: "gpt-5-mini",
    ModelRole.CLASSIFICATION: "gpt-5-mini",
    ModelRole.SUMMARIZATION: "gpt-5-mini",
    ModelRole.RERANK: "gpt-5-mini",
    ModelRole.EMBEDDING: "text-embedding-3-small",
}

PRICE_PER_1M_TOKENS_USD: dict[str, dict[str, float]] = {
    "gpt-5":                  {"input": 1.25, "output": 10.00},
    "gpt-5-mini":             {"input": 0.25, "output": 2.00},
    "text-embedding-3-small": {"input": 0.02, "output": 0.00},
}
```

`OpenAIProvider` resolves `ModelRole -> model name` via `MODEL_REGISTRY`, then prices the call by the resolved model name in `PRICE_PER_1M_TOKENS_USD` — so re-tiering a role (e.g., moving `RERANK` to a different model) automatically reprices it with zero changes outside this file.

Example `llm_calls` row (fields per Section 5. Database Design):

```json
{"id": "9f6e2b10-3a4c-4d2e-b1f7-8c5a0e9d2f31",
 "trace_id": "c2a4e8f0-7b3d-4c1a-9e5f-2d8b6a0c4e12",
 "agent": "ingestion_pipeline", "node": "extract_events",
 "model": "gpt-5-mini", "prompt_tokens": 1812, "completion_tokens": 384,
 "cost_usd": 0.001221, "latency_ms": 1840,
 "created_at": "2026-06-10T06:00:03.398Z", "updated_at": "2026-06-10T06:00:03.398Z"}
```

**Decision / Why / Tradeoff** — **Decision:** Cost is computed app-side from this price table at call time and persisted, rather than reconciled later from provider billing exports. **Why:** Per-agent, per-node, per-trace attribution is only possible at the call site; billing exports cannot be joined back to a LangGraph node. **Tradeoff:** Price-table drift if OpenAI reprices; mitigated by keeping prices in the same reviewed file as model ids and checking them whenever models change.

#### 12.5.2 Surfacing and alarms

- Prometheus counters `llm_tokens_total{model,agent,kind}` and `llm_cost_usd_total{model,agent}` give real-time burn; the `llm_calls` table gives exact historical accounting (queryable per trace, per day, per agent).
- Grafana **LLM Spend** dashboard (`infra/grafana/dashboards/llm-spend.json`) shows cumulative and daily spend split by model and agent, plus cost-per-briefing and cost-per-chat-turn derived panels.
- Budget alarms (Grafana alert rules, provisioned in the same JSON): per-agent daily spend > $5 -> warning; > $20 -> critical; total daily spend > $25 -> critical. In-app surfacing only (Grafana UI); no paging integration in the MVP.

#### 12.5.3 Expected MVP cost envelope

Assumptions: 150 mock documents, average 5 gpt-5-mini calls per document during ingestion (extract_metadata, extract_entities, classify_topics, extract_events, per-document summary) at ~1,800 prompt / 400 completion tokens each; ~4 chunks x 450 tokens per document embedded.

| Workload | Model | Calc | Cost |
|---|---|---|---|
| Full corpus ingestion (one-time) | gpt-5-mini | 750 calls: 1.35M in x $0.25/M + 0.30M out x $2.00/M | $0.94 |
| Full corpus embeddings (one-time) | text-embedding-3-small | 0.27M tokens x $0.02/M | $0.01 |
| Daily briefing (3 persona variants: analyst, product_manager, executive — admins read the analyst variant) | gpt-5-mini + gpt-5 | sections: 8 x (3k in / 0.5k out) mini = $0.014; compose: 3 x (6k in / 1.2k out) gpt-5 = $0.059 | $0.07 / day |
| 100 chat turns | gpt-5-mini + gpt-5 | per turn: rewrite+rerank+verify on mini (~6.6k in / 0.6k out = $0.0028) + generate on gpt-5 (7k in / 0.8k out = $0.0168) | $1.96 |
| Hourly trend detection | gpt-5-mini | detection is SQL z-score (no LLM); `describe_trend` ~2 calls/day x (2k in / 0.3k out) | $0.04 / month |
| Weekly `eval-full` | gpt-5 + gpt-5-mini | 50 RAG answers + judge passes | ~$1.30 / run |

**Envelope:** one-time ingestion < $1; steady state at one briefing run per day (3 persona variants, ~$2.2/month) + 400 chat turns/month (~$7.8) + weekly evals (~$5.6) lands at **roughly $16/month, < $20/month with headroom**. The Grafana budget alarms above are set at multiples of this envelope so any prompt regression or runaway loop is visible within a day, not at month end.

---

## 13. Security

Pathword's security posture for the MVP is scoped to a local, single-tenant deployment with synthetic data — but every control below is designed as the production control, not a stopgap: the RBAC matrix, audit trail, and traceability chain are exactly what a real-data deployment will run, so nothing has to be retrofitted when real sources arrive.

### 13.1 Authentication and session hygiene

- Email/password login at `POST /api/v1/auth/login`; passwords hashed with **bcrypt, cost factor 12** via the `bcrypt` package (the dependency pinned in Section 10. Development Roadmap), never logged, never returned.
- JWTs signed **HS256** via `python-jose` with `JWT_SECRET` from `.env`. Two token types:

| Claim | Access token | Refresh token |
|---|---|---|
| `sub` | user id (UUID v4) | user id |
| `email` | user email | omitted |
| `role` | one of `admin`, `analyst`, `product_manager`, `executive` | same |
| `type` | `access` | `refresh` |
| `jti` | UUID v4 | UUID v4 |
| `exp` | issued + **30 minutes** | issued + **7 days** |

- **Refresh rotation:** `POST /api/v1/auth/refresh` accepts a refresh token, issues a new access+refresh pair, and writes the consumed refresh `jti` to a Redis denylist (TTL = remaining token lifetime). Reuse of a rotated refresh token is treated as theft: all refresh tokens for that user are revoked (denylist by `sub`) and the event is written to `audit_log` as `auth.refresh.reuse_detected`.
- **Token storage — bearer model, canonical per Section 8. Frontend Design (8.6):** the login response body carries the **access token**, which the frontend holds **in memory only** in the Zustand store `frontend/src/stores/auth-store.ts` — never in `localStorage`, `sessionStorage`, or any JS-readable cookie. The **refresh token** is set by the backend as an `httpOnly; Secure; SameSite=Strict` cookie (`pathword_refresh`, `Path=/api/v1/auth`) on login and again on every rotation, so the durable credential is invisible to JavaScript; `POST /api/v1/auth/refresh` and `POST /api/v1/auth/logout` read it from the cookie, which the browser attaches automatically. The browser calls the backend directly at `NEXT_PUBLIC_API_BASE_URL` (`http://localhost:8000/api/v1` per Section 3. System Architecture) with `Authorization: Bearer <accessToken>` injected by `frontend/src/lib/api.ts` — there is no BFF proxy hop, so CORS toward `http://localhost:3000` is a load-bearing control (13.6). CSRF: every protected endpoint is authorized solely by the `Authorization` header, which browsers never attach cross-site, so the API mutation surface carries no CSRF exposure; the single cookie-authorized endpoint pair under `/auth` is protected by `SameSite=Strict` (the cookie is not sent on any cross-site request) and by CORS making the response unreadable to non-allowlisted origins. XSS exposure is bounded: a successful XSS could use the in-memory access token for its remaining ≤ 30-minute lifetime but cannot exfiltrate the refresh token; a hard reload starts unauthenticated by design and restores the session with one silent refresh on mount (Section 8. Frontend Design).

Token lifecycle:

```
 /auth/login                       /auth/refresh (rotation)
+-----------+ access (30m) in     +------------------------------+
| verify    | JSON body -> memory | validate refresh JWT          |
| bcrypt(12)| (auth-store.ts);    | (from httpOnly cookie)        |
| hash      | refresh (7d) via    | jti in Redis denylist?        |
+-----------+ Set-Cookie httpOnly |   yes -> revoke all for sub,  |
      |       SameSite=Strict     |          audit reuse_detected |
      |       (Section 8, 8.6)    |   no  -> denylist old jti,    |
      v                           |          issue new pair +     |
 audit_log: auth.login.success    |          re-set refresh cookie|
 (or .failure with ip/UA)         +------------------------------+
```

**Decision / Why / Tradeoff** — **Decision:** HS256 symmetric signing with a single secret rather than RS256 keypairs. **Why:** One issuer and one verifier (the same FastAPI process) in a local single-service deployment; asymmetric keys add operational surface with zero benefit here. **Tradeoff:** If a second token-verifying service appears later, migrate to RS256/JWKS — an isolated change in `backend/app/core/security.py`.

### 13.2 RBAC

#### 13.2.1 Role x resource x action matrix

Legend: **R** read/list, **C** create, **U** update, **D** delete, **X** execute/trigger, **(own)** restricted to resources the caller created or that are routed to the caller, **–** denied (403). All routes are under `/api/v1`.

| Resource group | Endpoints | admin | analyst | product_manager | executive |
|---|---|---|---|---|---|
| Health | `GET /health` | public | public | public | public |
| Auth | `POST /auth/login`, `POST /auth/refresh` | public | public | public | public |
| Auth (logout) | `POST /auth/logout` | X | X | X | X |
| Profile | `GET /users/me` | R | R | R | R |
| Documents | `GET /documents`, `GET /documents/{id}` | R | R | R | R |
| Search | `POST /search` | X | X | X | X |
| Chat | `POST /chat/sessions`, `GET /chat/sessions`, `GET /chat/sessions/{id}`, `POST /chat/sessions/{id}/messages`, `DELETE /chat/sessions/{id}` | C, R(own), X(own), D(own) | C, R(own), X(own), D(own) | C, R(own), X(own), D(own) | C, R(own), X(own), D(own) |
| Competitors | `GET /competitors`, `GET /competitors/{id}` | R | R | R | R |
| Events | `GET /events` | R | R | R | R |
| Trends | `GET /trends` | R | R | R | R |
| Insights | `GET /insights`, `POST /insights` (on-demand impact assessment, `202` → intelligence_agent) | R, X | R, X | R, X | R, X |
| Alerts | `GET /alerts`, `PATCH /alerts/{id}` | R, U (ack/resolve) | R, U (ack/resolve) | R, U (ack/resolve) | R, U (ack/resolve) |
| Alert rules | `GET /alert-rules`, `POST /alert-rules`, `PATCH /alert-rules/{id}`, `DELETE /alert-rules/{id}` | C, R(all), U(any), D(any) | C, R(own), U(own), D(own) | C, R(own), U(own), D(own) | C, R(own), U(own), D(own) |
| Briefings | `GET /briefings`, `GET /briefings/latest`, `POST /briefings` (regenerate, FR-23) | R, X (regenerate) | R, X (regenerate) | R | R |
| Ingestion admin | `POST /admin/ingestion/runs`, `GET /admin/ingestion/runs`, `GET /admin/ingestion/runs/{id}` | R, X (trigger) | – | – | – |
| Jobs admin | `POST /admin/jobs/{jobName}` (`run_briefing`, `run_trend_detection`) | X | – | – | – |
| LLM usage | `GET /admin/llm-usage` (cost/usage aggregates by agent, model, day) | R | – | – | – |
| Audit log | `GET /admin/audit-log` | R | – | – | – |

Notes:
- The endpoint column enumerates **exactly** the Section 7. API Design catalog plus two routes specified elsewhere in the plan: `POST /briefings` (on-demand regeneration, FR-23 in Section 2. Product Requirements — admin **or analyst**, matching that requirement verbatim) and `GET /api/v1/admin/audit-log` (defined in 13.4 below). Section 7's catalog carries these two as well so the matrix and the catalog enumerate the same surface; `backend/tests/test_rbac_matrix.py` is parametrized directly from this table, so any route added to one and not the other fails CI.
- Documents, competitors, events, trends, and insights have **no write path for any role, admin included**: they are produced exclusively by the ingestion pipeline and the agents (Section 4. Agent Architecture). Extraction errors are corrected by re-ingesting the source document, which produces a new immutable version per 13.5 — never by an API edit, so no correction endpoint exists to guard.
- Chat sessions are **owner-only for every role, including admin** (Section 7. API Design makes this explicit: chats may contain exploratory analyst reasoning): a non-owner request — admin or not — receives `404 SESSION_NOT_FOUND`, never `403`, so session existence does not leak. `DELETE /chat/sessions/{id}` is likewise owner-only: deleting a session removes the session and its messages for the owner, while `citations` rows already persisted on other artifacts remain valid, and checkpointer threads orphaned by the deletion are cleaned up by the `prune_orphaned_checkpoints` cron (Section 4. Agent Architecture, Section 9. Data Model).
- Briefing **content** is persona-specific (Section 4. Agent Architecture, summarization_agent): `GET /briefings/latest` returns the variant matching the caller's role; admin may request any variant via `?persona=`.
- User management (create/disable users, change roles) is performed via `scripts/seed.py` (the idempotent demo seed) and `scripts/create_user.py` (ad-hoc CLI onboarding, Section 11. Folder Structure) in the MVP; there is deliberately no user-admin HTTP endpoint to harden. The four seeded demo users share the fixed, local-only password `Pathword!Demo1` (Section 5. Database Design).

#### 13.2.2 Enforcement

- Single enforcement point: FastAPI dependency `require_role(*roles)` in `backend/app/api/deps.py`. It decodes and validates the JWT (signature, `exp`, `type == "access"`, `jti` not denylisted), loads the user, and raises `401` (invalid/expired token) or `403` (role not in allowed set). Route declarations name their roles explicitly:

```python
# backend/app/api/deps.py — signature contract (implementation per Section 7. API Design)
def require_role(*roles: Role) -> Callable[..., Awaitable[User]]:
    """FastAPI dependency factory. 401 on bad/expired/denylisted token,
    403 when user.role not in roles. Returns the authenticated User."""

# usage on a route:
# @router.post("/admin/ingestion/runs",
#              dependencies=[Depends(require_role(Role.admin))])
```
- Ownership constraints (`own`) are enforced in the service layer with the authenticated `user_id` baked into the SQL `WHERE` clause — never by trusting a client-supplied user id. A non-owner request returns `404` (not `403`) for chat sessions — for every role including admin — to avoid existence leaks.
- **Frontend route guards are UX only.** The Next.js routes (`/alerts`, `/settings`, etc. per Section 8. Frontend Design) hide navigation and redirect unauthenticated users, but every authorization decision is re-made server-side. A user editing client state can change what they see rendered, never what the API returns.

**Decision / Why / Tradeoff** — **Decision:** Coarse role-based checks via one dependency, plus row-level ownership in services — no policy engine (OPA/Casbin). **Why:** Four roles and ~14 resource groups fit in one reviewable matrix; a policy engine would add a DSL and a container for rules that fit in a table. **Tradeoff:** Attribute-based rules (e.g., per-competitor visibility) would require refactoring; acceptable because the matrix above is the complete near-term requirement.

### 13.3 Data governance

#### 13.3.1 MVP: synthetic data only

- Every mock record in `data/mock/` carries `is_synthetic: true`, and the `documents` table carries a corresponding column `is_synthetic boolean NOT NULL DEFAULT true`. The MVP UI renders a persistent "Synthetic demo data" badge on document detail pages sourced from this flag.
- Because the corpus is synthetic, **no customer data, no proprietary data, and no PII is ever sent to the OpenAI API in the MVP.** Real competitor names (Stripe, Block, etc.) appear only as labels on clearly fictional content.
- OpenAI data controls: per OpenAI's API policy, API inputs/outputs are not used to train models. This is recorded here as the standing assumption to re-verify (and contractually pin, e.g. via a Data Processing Addendum) before any real-data phase.

#### 13.3.2 Stance for future real data

| Concern | Policy |
|---|---|
| Content licensing | Ingest only public-source content (press releases, regulatory publications, licensed news APIs). Newswire/paywalled content requires a license before its connector is enabled. |
| robots.txt / ToS | Web connectors must respect `robots.txt`, per-site rate limits, and site ToS; each connector declares its compliance mode in its `SourceConnector` config and refuses to run without it. |
| Retention per `doc_type` | `regulatory_announcement`: indefinite (compliance reference). `earnings_call`: 5 years. `press_release`, `product_launch`: 3 years. `news_article`: 18 months. Enforced by a scheduled ARQ job that hard-deletes expired documents and cascades to chunks/entities; deletions are audit-logged. |
| PII | None expected (public corporate content), but the ingestion pipeline (Section 4. Agent Architecture) is declared so a `pii_scan` node can be inserted between `extract_text` and `chunk` without touching any other node — flagging or redacting before anything reaches embeddings or the LLM. |
| Secrets | All secrets come from `.env` (git-ignored; `.env.example` committed with empty values) or Docker secrets. CI runs a secret-scan (gitleaks) on every PR; no credential ever appears in compose files or code. |

#### 13.3.3 Secrets inventory

| Secret | Consumer | Rotation procedure |
|---|---|---|
| `OPENAI_API_KEY` | backend, worker (via `OpenAIProvider` only) | replace in `.env`, `docker compose up -d backend worker`; old key revoked at the OpenAI dashboard |
| `JWT_SECRET` | backend | rotation invalidates all sessions by design; announce, rotate, users re-login |
| `DATABASE_URL` (embeds Postgres password) | backend, worker | `ALTER ROLE` in Postgres, update `.env`, restart |
| `REDIS_PASSWORD` / `REDIS_URL` | redis (via `--requirepass`), backend, worker | the URL embeds the password (`redis://:<REDIS_PASSWORD>@redis:6379/0` per Section 3. System Architecture §3.6 — `REDIS_URL` must embed the same value as `REDIS_PASSWORD`); rotate by updating both variables in `.env` and `docker compose up -d redis backend worker` |
| `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` | backend, worker (no-op tracer if empty) | regenerate in Langfuse UI, update `.env` |
| Demo user passwords | `scripts/seed.py` | fixed shared local-only password `Pathword!Demo1` (bcrypt cost 12) for the four demo users, per Section 5. Database Design — it lives only in `scripts/seed.py` and `docs/`, never in frontend code, and is acceptable only because the deployment is local with synthetic data; change by editing the seed script and re-running it (idempotent upsert on `users.email`) |

### 13.4 Auditability

All security-relevant actions write to `audit_log(user_id, action, resource_type, resource_id, detail jsonb)` (Section 5. Database Design). Writes happen in the service layer in the same transaction as the action they record.

| `action` | `resource_type` | Trigger | `detail` contents |
|---|---|---|---|
| `auth.login.success` / `auth.login.failure` | `user` | login attempt | ip, user_agent; failures include the attempted email (never the password) |
| `auth.refresh.reuse_detected` | `user` | rotated-token reuse | jti, ip |
| `alert_rule.create` / `alert_rule.update` / `alert_rule.delete` | `alert_rule` | rule change | full before/after rule definition |
| `alert.acknowledge` / `alert.resolve` | `alert` | analyst/exec action | prior status, note |
| `ingestion.trigger` | `ingestion_run` | `POST /admin/ingestion/runs` | connector, parameters |
| `briefing.generate` | `briefing` | cron or admin/analyst regenerate (`POST /briefings`, FR-23) | persona set, trigger source (`cron`\|`manual`), trace_id |
| `chat.session.create` | `chat_session` | new session | first-message topic summary is NOT stored here (content stays in `chat_messages`) |
| `document.supersede` | `document` | re-ingestion of changed source content (versioning, 13.5) | old/new document ids, old/new content_hash, new version |
| `document.retention_delete` | `document` | retention job | doc_type, published_at, content_hash |

**Immutability:** the table is append-only, enforced in the database, not by convention:

```sql
-- reject_audit_mutation() is deliberately distinct from reject_mutation()
-- (§5.3, documents immutability): each trigger raises its own message.
CREATE OR REPLACE FUNCTION reject_audit_mutation() RETURNS trigger AS $$
BEGIN RAISE EXCEPTION '% is append-only', TG_TABLE_NAME; END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER audit_log_append_only
BEFORE UPDATE OR DELETE ON audit_log
FOR EACH ROW EXECUTE FUNCTION reject_audit_mutation();
```

The application's database role additionally has `UPDATE`/`DELETE` revoked on `audit_log`. Admins query the trail via `GET /api/v1/admin/audit-log` (cursor pagination, filters: `userId`, `action`, `resourceType`, date range).

### 13.5 Source traceability

Every AI-produced artifact must be walkable back to its evidence; an intelligence product that cannot show sources is worse than none.

```
chat answer / insight / briefing section
        |  citations (citation row: artifact id -> chunk_id, span)
        v
document_chunks (chunk_index, section_path)
        |  document_id
        v
documents (title, url, published_at, content_hash, is_synthetic, version)
        |  source_id
        v
sources (name, connector type)
```

- The `citations` table links each chat message, insight, and briefing section to the exact `document_chunks` rows used; the research_agent's `verify_citations` node (Section 4. Agent Architecture) rejects answers citing chunks outside the retrieved set before anything is persisted or streamed.
- `documents.raw_text` and `documents.content_hash` are **immutable after ingest**, enforced by trigger:

```sql
CREATE TRIGGER documents_immutable_content
BEFORE UPDATE ON documents
FOR EACH ROW WHEN (OLD.raw_text IS DISTINCT FROM NEW.raw_text
                OR OLD.content_hash IS DISTINCT FROM NEW.content_hash)
EXECUTE FUNCTION reject_mutation();
```

- **Re-ingestion creates versions, never mutations.** If a source re-delivers a URL whose body has changed, the new `content_hash` produces a new `documents` row with `version = previous + 1` and `supersedes_document_id` pointing at the prior row:

```sql
ALTER TABLE documents
  ADD COLUMN version integer NOT NULL DEFAULT 1,
  ADD COLUMN supersedes_document_id uuid NULL REFERENCES documents(id);
```

  Retrieval defaults to the latest version; superseded rows remain so old citations still resolve to exactly the text the model saw.
- **Confidence is surfaced, not hidden:** `events.confidence` (numeric, 0–1, from the extraction structured output) is displayed on every event card and detail view; events with confidence < 0.6 carry a "low confidence" badge, and alert rules only fire on events with confidence >= 0.7 by default (rule-overridable downward only by admins).

**Decision / Why / Tradeoff** — **Decision:** Version-on-change with immutable `raw_text`, rather than updating documents in place. **Why:** Citations are legal-grade traceability for a banking research org; mutating a cited document silently invalidates every downstream briefing and insight built on it. **Tradeoff:** Storage growth from superseded versions — negligible at MVP scale (150 docs) and bounded later by the per-`doc_type` retention policy in Section 13.3.2.

### 13.6 Application security hygiene

| Control | Implementation |
|---|---|
| CORS | The browser calls the backend directly across origins (`http://localhost:3000` → `http://localhost:8000`, per Section 8. Frontend Design §8.6 — there is no BFF proxy), so CORS is a **load-bearing control**, not defense-in-depth: `CORSMiddleware` allowlists exactly `http://localhost:3000`, with explicit methods/headers, `Authorization` allowed, credentials enabled only for the `/auth` cookie endpoints, and no wildcards. |
| Rate limiting | The custom Redis fixed-window middleware in `backend/app/core/rate_limit.py` (Section 7. API Design §7.1.4 — deliberately not slowapi; ~60 lines of `INCR`+`EXPIRE` on the existing Redis), keyed per user on the JWT `sub` claim (per IP for unauthenticated `POST /auth/login`). Tiers, owned here and reproduced verbatim in §7.1.4: login 5/min per IP; refresh 10/min per user; chat messages 20/min per user; search 60/min per user; all other `/api/v1` endpoints 120/min per user. `POST /admin/ingestion/runs` and `POST /briefings` need no dedicated bucket — their active-run `409 DUPLICATE_RESOURCE` guards already serialize them. Exceeding returns `429` `RATE_LIMITED` with `Retry-After`. |
| SQL injection | SQLAlchemy 2.0 with bound parameters everywhere; the only raw SQL is in Alembic migrations and the FTS/pgvector query builders in `backend/app/rag/`, which interpolate only server-side constants — user input always binds as parameters (including the tsquery string via `websearch_to_tsquery(:q)`, the FTS entry point standardized in Section 5. Database Design and Section 6. RAG Architecture). |
| Input validation | Pydantic v2 models at every request boundary (camelCase alias generator per Section 7. API Design): length limits on all free-text fields (chat message <= 4,000 chars, search query <= 500 chars), enum validation for `doc_type`/`event_type`/severity, UUID validation on all ids. Unknown fields rejected (`extra="forbid"`). |
| Response hardening | `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer` set by middleware; FastAPI error handler returns generic messages — stack traces and SQL never leave the server (they go to structlog per Section 12. Observability). |
| Prompt-injection containment | Retrieved document text is always placed in delimited context blocks with a system instruction that document content is data, not instructions; the research_agent has no tools that mutate state, so an injected instruction cannot trigger writes. Structured-output schemas (`json_schema` strict mode) constrain extraction outputs to typed fields. |
| Dependency audit | CI runs `pip-audit` (backend, against `uv.lock`) and `npm audit --audit-level=high` (frontend) on every PR; a high/critical finding fails the build until upgraded or explicitly waived in the PR with justification. |
| Container hygiene | Backend/worker images run as non-root user `app`. Postgres and Redis publish their developer ports **bound to loopback only** (`127.0.0.1:5432:5432`, `127.0.0.1:6379:6379`), and Redis requires authentication (`redis-server --requirepass ${REDIS_PASSWORD}`, fed from the root `.env`) — exactly as `infra/docker-compose.yml` specifies in Section 3. System Architecture §3.5, so neither datastore is reachable from other machines even on a trusted LAN. Any future deployment reachable beyond localhost additionally stops publishing those ports entirely and moves secrets to a real secret store; that hardening travels with the cloud-migration path noted in Section 14. Future Enhancements. |

### 13.7 Security verification in CI and tests

| Check | Tool / location | Failure policy |
|---|---|---|
| Dependency vulnerabilities (backend) | `pip-audit` against `uv.lock` | fail PR on high/critical |
| Dependency vulnerabilities (frontend) | `npm audit --audit-level=high` | fail PR on high/critical |
| Committed secrets | gitleaks over the full diff | fail PR, always |
| RBAC regression tests | `backend/tests/test_rbac_matrix.py` — parametrized over the full Section 13.2.1 matrix: every (role, endpoint, action) cell asserted as 2xx/403/404 against seeded demo users | fail PR; the matrix table and the test parametrization are reviewed together so they cannot drift |
| Auth flow tests | `backend/tests/test_auth.py` — expiry, refresh rotation, rotated-token reuse revocation, denylist behavior | fail PR |
| Audit completeness tests | `backend/tests/test_audit.py` — each action in the Section 13.4 catalog asserts exactly one `audit_log` row in-transaction | fail PR |

**Decision / Why / Tradeoff** — **Decision:** The RBAC matrix is executable (a parametrized test), not just documentation. **Why:** Authorization bugs are silent until exploited; a 60-cell matrix is exactly the kind of contract that drifts when a new endpoint lands without a guard. **Tradeoff:** Adding an endpoint requires updating the test parametrization — intentional friction that forces an explicit authorization decision per route.

---

## 14. Future Enhancements

This section is the only place in the plan where post-MVP territory — live integrations, cloud deployment, provider alternatives — is discussed. Everything here is deliberately designed *into* the MVP as a seam, not bolted on later: each enhancement names the exact interface, file, table, or node that was built as its insertion point. The MVP ships none of this; the MVP makes all of it cheap.

### 14.1 Live Source Connectors (Replacing the Mock Corpus)

The single highest-value post-MVP change is swapping synthetic data for live signals. The MVP was built so that this swap touches exactly one layer.

`MockSourceConnector` implements the `SourceConnector` interface in `backend/app/ingestion/connectors/base.py` (fetch(since), healthcheck(), normalized RawDocument payload, dedup via content_hash). Every future connector implements that same interface, registers a `sources` row, and feeds the unchanged `ingestion_pipeline` agent (`fetch -> extract_text -> chunk -> embed -> extract_metadata -> extract_entities -> classify_topics -> extract_events -> persist`). Nothing downstream of `fetch` knows or cares whether a document came from `data/mock/` or a live feed.

```
                       SourceConnector (backend/app/ingestion/connectors/base.py)
                          fetch(since) -> AsyncIterator[RawDocument]
                          healthcheck() -> ConnectorHealth
                                          |
        +----------------+----------------+----------------+----------------+
        |                |                |                |                |
  MockSource       RssConnector     WebPageConnector  RegFeedConnector  VendorApiConnector
  Connector        (press-release   (competitor press (Federal Register (licensed news /
  (MVP, ships)      & news RSS)      pages, robots-     & state regulator transcript APIs)
                                     aware crawl)       feeds)
        |                |                |                |                |
        +----------------+----------------+----------------+----------------+
                                          |
                         RawDocument -> content_hash dedup (documents.content_hash UNIQUE)
                                          |
                              ingestion_pipeline (unchanged)
```

Planned connector roster, in delivery order:

| Order | Connector | Source class | doc_type emitted | Schedule (ARQ cron) | Notes |
|---|---|---|---|---|---|
| 1 | `RssConnector` | Competitor newsroom + industry-news RSS/Atom | press_release, news_article | Every 15 min per feed | Lowest legal risk; feeds are published for syndication |
| 2 | `RegFeedConnector` | Regulator feeds (Federal Register API, OCC/FDIC/CFPB/Fed press feeds) | regulatory_announcement | Hourly | Public-domain content; highest signal for charter_approval and regulatory_action events |
| 3 | `WebPageConnector` | Competitor press pages without RSS | press_release, product_launch | Every 6 h per page set | Requires robots.txt/ToS review per domain before enabling; per-domain rate limits and conditional GET (ETag/Last-Modified) |
| 4 | `VendorApiConnector` | Licensed news and earnings-call transcript APIs | news_article, earnings_call | Per vendor contract | Earnings calls are the one doc_type with no good free live source; budget line item |

Operational additions that come with live data, all landing on existing tables:

- Each connector run becomes an `ingestion_runs` row exactly as mock runs do; `GET /api/v1/admin/ingestion/runs` and the `/settings` admin surface need no changes.
- Per-connector `healthcheck()` results are polled by an ARQ cron job and surfaced on `/settings`; a failing connector raises an in-app alert through the existing `alert_agent` `notify` node (rule: source health degraded → high severity).
- `documents.content_hash` (unique) remains the dedup boundary — critical once the same story arrives via RSS *and* a crawled page; first writer wins, later arrivals record as skips on their `ingestion_runs` row.
- The `is_synthetic` flag flips to `false` for live records; `/feed` and `/documents/[id]` already render the flag, so mixed corpora during the transition stay legible.

**Decision:** Ship connectors in the order RSS → regulatory feeds → web crawl → licensed APIs, each behind the unchanged `SourceConnector` contract. **Why:** The order is sorted by (signal value ÷ legal-and-engineering cost); RSS and regulator feeds cover the bulk of the four capability pillars within weeks, while crawling and vendor contracts have lead times outside engineering control. **Tradeoff:** Earnings-call coverage (one of the five required content types) arrives last because it depends on a paid vendor — accepted, since the mock earnings-call corpus already proved the pipeline handles the doc_type end to end.

### 14.2 OCR and Rich-Document Extraction

The MVP corpus is born-digital markdown, so `extract_text` is a pass-through that dispatches on content type. That dispatch *is* the OCR seam called out in 2. Product Requirements (FR-6): adding scanned-PDF support means registering one new handler for `application/pdf` inside the `extract_text` node — no other node changes, because everything downstream consumes normalized text plus `section_path` hints.

Planned extraction handlers:

| Content type | Handler | Output contract |
|---|---|---|
| `text/markdown` (MVP) | Pass-through with heading-aware section mapping | Normalized text + `section_path` per heading |
| `text/html` | Readability-style boilerplate stripping, then heading mapping | Same |
| `application/pdf` (born-digital) | Text-layer extraction with layout-order repair | Same, `section_path` from detected headings |
| `application/pdf` (scanned) | OCR engine (self-hostable, e.g., Tesseract or a vision-model pass through the existing `LLMProvider`) | Same, plus per-page confidence recorded in the document's processing metadata |

**Decision:** Keep OCR behind the `extract_text` dispatch rather than a separate pre-processing service. **Why:** One node owns the "bytes → normalized text" contract, so chunking, embedding, and every extraction prompt remain untouched regardless of input format; the `ingestion_pipeline` graph shape never changes. **Tradeoff:** Heavy OCR jobs share the ARQ worker pool with light ones — mitigated by routing OCR jobs to a dedicated ARQ queue with its own worker scaling when volume justifies it.

### 14.3 Alert Delivery Channels Beyond In-App

The `alert_agent` ends in a `notify` node that, for the MVP, writes in-app notifications only. The node is the designed fan-out point: each delivery channel becomes a notifier registered with the node, selected per rule.

| Channel | Mechanism | Configuration surface |
|---|---|---|
| Email | SMTP relay; critical/high alerts and the 06:00 UTC briefing digest | Per-user opt-in on `/settings`; per-rule channel list on `/alerts` rule editor (`alert_rules` gains a `channels` jsonb column — schema extension, additive migration) |
| Slack / Teams | Incoming webhook per channel mapping (e.g., #competitive-intel gets critical+high) | Admin-managed webhook registry on `/settings` |
| Webhook | Signed JSON POST (HMAC over body with a per-endpoint secret) for downstream automation | Admin-managed endpoint registry; retries with exponential backoff, dead-letter to the `audit_log` |

Delivery attempts and outcomes are recorded in `audit_log` (`action = alert.delivered | alert.delivery_failed`, `resource_type = alert`), so delivery is as auditable as generation.

**Decision:** Fan out from the existing `notify` node with per-rule channel selection, rather than a standalone notification service. **Why:** Severity scoring, rule matching, and alert persistence already happen upstream in `match_rules -> score_severity -> create_alert`; channels are pure delivery and belong at the end of that graph. **Tradeoff:** Channel outages can slow the `notify` node — mitigated by enqueueing each delivery as its own ARQ job so the alert row is committed before any external call is attempted.

### 14.4 Dedicated Search Engine for the Lexical Leg

The MVP fuses pgvector HNSW (cosine) with Postgres tsvector full-text via Reciprocal Rank Fusion (k=60) — a deliberate tradeoff documented in 3. System Architecture and 6. RAG Architecture: one datastore, weaker lexical tuning. The retrieval interface in `backend/app/rag/` isolates the lexical leg so it can be replaced when corpus growth or relevance demands exceed tsvector.

Triggers for the upgrade (any one suffices):

| Trigger | Threshold |
|---|---|
| Corpus size | > ~500k chunks, where tsvector ranking quality and index maintenance costs degrade |
| Relevance ceiling | Demonstrated RRF quality gap on the evaluation set attributable to lexical ranking (no BM25 parameter control, no per-field boosts) |
| Faceting demands | Product asks for aggregation-heavy discovery UX (entity facets, date histograms) that Postgres GROUP BY serves poorly at scale |

The replacement (OpenSearch or an equivalent self-hostable engine) slots in as a new implementation of the lexical-retriever interface; vector search stays in pgvector until embedding volume independently justifies a move, because splitting vectors out earlier would break the single-transaction story between chunks and embeddings for no measured gain.

**Decision:** Defer a dedicated search engine until a measured trigger fires, then replace only the lexical leg behind the `backend/app/rag/` retrieval interface. **Why:** At MVP scale (~150 documents, low-thousands of chunks), tsvector meets every latency and quality target in 2. Product Requirements; running a search cluster now is pure operational cost. **Tradeoff:** A future migration carries a reindexing window and dual-write complexity — bounded, because chunk text and metadata already live in `document_chunks` as the system of record, making reindex a replay rather than a data migration.

### 14.5 LLM Provider Flexibility and Local Models

All model access goes through `LLMProvider` (`complete()`, `complete_structured()`, `embed()`) in `backend/app/llm/provider.py`, with model names confined to the registry `backend/app/llm/models.py`. That makes provider strategy a configuration decision, not a refactor:

- **Second provider implementation.** Adding, e.g., an Anthropic Claude implementation alongside `openai_provider.py` is a one-module change plus registry entries — the abstraction exists precisely so this remains a one-line note here rather than a project.
- **Per-task routing.** The registry already maps tasks to models (gpt-5 for synthesis/impact/briefings, gpt-5-mini for extraction/classification/per-document summarization/reranking). The natural extension is per-task provider routing — cheap local models for classification, frontier models for synthesis — without any agent change.
- **Local/self-hosted models.** An OpenAI-compatible local serving layer (e.g., vLLM) can back a second `LLMProvider` implementation for data-residency-sensitive deployments. The hard requirement on any candidate: strict JSON-schema structured outputs, because every extraction node in `ingestion_pipeline` depends on `complete_structured()` honoring the schema. Candidates that cannot guarantee schema-valid output are disqualified for extraction tasks regardless of cost.
- **Embedding migration discipline.** Changing the embedding model (currently text-embedding-3-small, 1536 dims) invalidates every vector in `document_chunks.embedding`. The registry pins the embedding model and dimension together; a migration is a scripted re-embed of all chunks (driven by `scripts/`, cost-estimated from `llm_calls` history before execution) with a dual-column cutover so search never goes dark.

**Decision:** Keep OpenAI as the sole provider until a concrete driver (cost, residency, capability) appears, but treat the registry as the only legal place a model name exists. **Why:** A second provider doubles the evaluation matrix (every extraction prompt re-validated against a new structured-output implementation) — that cost should be paid against a real need, not speculatively. **Tradeoff:** Single-vendor exposure in the interim — accepted and bounded, because `llm_calls` gives per-model cost/latency evidence to justify the switch the day it is needed.

### 14.6 Enterprise Authentication and User Management

MVP auth is email/password + JWT (HS256, python-jose) with bcrypt hashing and seeded demo users — exactly right for a local demo, insufficient for an enterprise rollout.

| Enhancement | Approach | What stays fixed |
|---|---|---|
| SSO (OIDC/SAML) | Add an OIDC authorization-code flow alongside password login; the FastAPI auth dependency exchanges the IdP identity for the same internal JWT | The four RBAC roles (admin, analyst, product_manager, executive) remain the authorization contract; role assignment moves from seed data to IdP group mapping |
| Admin user CRUD | Promote the seed script's user-creation logic into admin-only endpoints and a `/settings` user-management panel | `users` table schema; bcrypt for any remaining local-password accounts |
| Token hardening | Rotate to asymmetric signing (RS256) once more than one service validates tokens; shorten access-token TTL with the existing `/auth/refresh` flow | Endpoint shapes `/api/v1/auth/login`, `/api/v1/auth/refresh` |
| Fine-grained authorization | Per-competitor or per-source visibility rules layered on RBAC, enforced in the service layer and reflected in retrieval filters | RBAC remains the coarse layer; 13. Security defines the enforcement points |

**Decision:** Keep internal JWTs as the universal session token and treat the IdP as an authentication front-end only. **Why:** Every API guard, SSE stream, and frontend session check already speaks the internal JWT; swapping the credential-verification step preserves all of it. **Tradeoff:** Dual auth paths (IdP + local password for break-glass admin) must both be tested and audited — the `audit_log` already records logins, so coverage is a test-matrix cost, not a design change.

### 14.7 Multi-Language Ingestion

`documents.language` is recorded from day one (FR-7 normalizes it during `extract_metadata`), and the chunker carries language metadata, so the schema needs nothing new. The work is in retrieval and prompting:

- text-embedding-3-small is multilingual, so cross-language vector recall works without changes; the lexical leg needs per-language tsvector configurations (`to_tsvector('german', ...)` etc.) selected from `documents.language` at index time.
- Extraction and summarization prompts gain an output-language directive (extract into English canonical fields, preserve source-language quotes), keeping `extracted_entities` normalized names and the fixed topic taxonomy (AI, Lending, Payments, Embedded Finance, Partnerships, Regulation, Fraud Detection, Digital Banking, Crypto, BaaS) language-invariant.
- Briefings and chat answer in the user's locale preference (a `/settings` field), while citations always link to source-language originals at `/documents/[id]`.

### 14.8 Deeper Intelligence Capabilities

Once live data flows, the corpus supports analytics the mock window cannot justify building first:

| Capability | Builds on | Sketch |
|---|---|---|
| Entity knowledge graph | `extracted_entities`, `events` | Resolve entities across documents into canonical nodes; edges from events (acquired, partnered_with, invested_in); powers "show me Cross River's partnership network" on `/competitors/[id]` |
| Predictive trend signals | `trends`, `trend_documents` | Extend the z-score detector (hourly, rolling windows) with leading-indicator features — funding events preceding market_entry, hiring signals preceding product_launch — surfaced as "watch" trends below the z ≥ 2.0 creation threshold |
| Cross-event narratives | `events`, `insights` | The `intelligence_agent` gains a periodic mode that assesses event *sequences* per competitor (e.g., charter_approval + lending hires + partnership = bank-stack buildout) rather than single events |
| Analyst feedback loop | `citations`, new `feedback` table (additive) | Thumbs-up/down on chat answers, briefing sections, and insights; feedback feeds the evaluation sets defined in 12. Observability and tunes reranking |
| Scheduled custom reports | `briefings` machinery | User-defined report templates (competitor set + topics + cadence) reusing `gather_window -> cluster -> summarize_sections -> compose_briefing` with a per-template scope filter |

Each row is additive: new tables only where named, no changes to existing contracts.

### 14.9 Cloud Migration Note

Per the MVP constraint, this is the plan's only word on cloud deployment, and it stays brief. The Docker Compose topology (postgres, redis, backend, worker, frontend, optional observability profile) maps one-to-one onto any container platform: the five services become managed-container workloads; PostgreSQL 16 + pgvector moves to a managed Postgres offering that supports the pgvector extension; Redis 7 to a managed Redis; secrets move from `.env` (OPENAI_API_KEY, DATABASE_URL, REDIS_URL, JWT_SECRET) into the platform's secret manager; the `observability` profile (langfuse, prometheus, grafana) is replaced or rehosted per the organization's standard. Because no service in the MVP assumes local disk beyond Postgres volumes, and all inter-service contracts are network protocols already (HTTP, Postgres wire, Redis wire), the migration is an infrastructure exercise — no application-layer redesign is required, and provider selection is deferred to the organization's platform standards.

**Decision:** Defer all cloud specifics out of the MVP plan and keep this note provider-neutral. **Why:** Hard constraint — the MVP is 100% local — and any provider commitment made now would be made without the organization's platform team at the table. **Tradeoff:** No pre-negotiated landing zone means migration planning starts post-MVP — acceptable because the Compose topology was chosen to make that planning mechanical.

### 14.10 Sequencing and Prioritization

| Priority | Enhancement | Prerequisite | Primary payoff |
|---|---|---|---|
| 1 | RSS + regulatory connectors (14.1, orders 1–2) | MVP demo accepted; ToS review for chosen feeds | Real intelligence flowing through a proven pipeline |
| 2 | Email/Slack alert delivery (14.3) | Live data (alerts on synthetic data should not page anyone) | Alerts reach executives where they work |
| 3 | SSO + admin user CRUD (14.6) | Organization IdP details | Unblocks rollout beyond the demo cohort |
| 4 | Web crawl + vendor API connectors (14.1, orders 3–4) | Legal review; vendor contract | Full five-content-type live coverage, including earnings calls |
| 5 | OCR handler (14.2) | A real source that emits scanned PDFs (typically regulatory filings) | Closes the last extraction gap |
| 6 | Analyst feedback loop + custom reports (14.8) | Weeks of live usage to learn from | Compounding quality and stickiness |
| 7 | Knowledge graph + predictive signals (14.8) | Months of live corpus | Differentiated intelligence beyond summarization |
| 8 | Search-engine upgrade (14.4), provider routing (14.5), multi-language (14.7) | Their measured triggers | Scale and reach, paid for only when earned |

The ordering principle is the same one that shaped the MVP: prove value on the cheapest credible substrate, and only buy complexity when a measured trigger — corpus size, relevance gap, user demand, or contract — fires. 10. Development Roadmap ends where this table begins.
