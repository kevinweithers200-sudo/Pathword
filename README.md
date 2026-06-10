# Pathword

Pathword is an AI-powered market intelligence platform for banking and fintech teams. It ingests competitor signals, regulatory filings, and industry news; runs LangGraph agents to extract structured events, entities, and trends; and surfaces them through a Next.js dashboard with RAG-powered chat. The entire stack runs locally via Docker Compose — no cloud account required beyond an OpenAI API key.

## Quickstart

```sh
cp .env.example .env
# Open .env and set OPENAI_API_KEY=sk-...
just up && just migrate && just seed
```

Open [http://localhost:3000](http://localhost:3000) and log in with a seeded demo user.

## Implementation Plan

See [`docs/superpowers/plans/2026-06-10-market-intelligence-platform-mvp.md`](docs/superpowers/plans/2026-06-10-market-intelligence-platform-mvp.md) for the authoritative architecture, data model, API design, and phased roadmap.
