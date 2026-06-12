"""Backfill the generative intelligence surfaces by running the REAL agents (#36).

The trend/briefing crons are anchored at *now*, but the synthetic corpus is
historical (months old), so the as-of-now jobs find nothing to summarise. This
script runs the **production agent entry points** over the corpus so the
dashboards (insights, alerts, briefings, and — corpus-density permitting —
trends) show live, fully-cited intelligence:

- ``run_intelligence(event_id)`` — one cited impact assessment per qualifying event
  (idempotent: an event that already has an insight short-circuits to a no-op).
- ``run_alert_evaluation(subject_type, subject_id)`` — the alert_agent evaluates the
  seeded rules against events, raising alerts.
- ``run_briefing(window_start, window_end)`` — the summarization_agent composes the
  three persona briefings over the corpus's own window.
- ``run_trend_detection(run_at)`` — anchored at the corpus's most-recent
  ``published_at`` so the rolling window covers real documents. (With a sparse
  corpus the §4.5 z>=2 / >=5-docs-per-window threshold may legitimately detect zero
  trends — that is a real signal, not a failure.)

Every value written comes from these agents computing over real documents — this is
NOT seeded/fabricated data. Run it inside the worker container (real OPENAI_API_KEY +
DATABASE_URL), like ``just seed`` / ``just ingest``:

    docker compose -f infra/docker-compose.yml exec worker \
        uv run python -m scripts.populate_intelligence --insights 10 --alerts 8

``--dry-run`` reports what would run (counts only) without any LLM calls or writes.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parents[1] / "backend"
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from datetime import UTC, datetime, timedelta  # noqa: E402

from sqlalchemy import func, select  # noqa: E402

from app.agents.alert_agent import run_alert_evaluation  # noqa: E402
from app.agents.intelligence_agent import (  # noqa: E402
    QUALIFYING_EVENT_TYPES,
    QUALIFYING_MIN_CONFIDENCE,
    run_intelligence,
)
from app.agents.summarization_agent import run_briefing  # noqa: E402
from app.agents.trend_agent import run_trend_detection  # noqa: E402
from app.core.db import dispose_engine, get_sessionmaker, init_engine  # noqa: E402
from app.llm import SqlAlchemyLLMCallRecorder, get_provider  # noqa: E402
from app.models.document import Document  # noqa: E402
from app.models.event import Event  # noqa: E402
from app.models.insight import Insight  # noqa: E402


async def _qualifying_events_without_insight(session, limit: int) -> list[str]:
    rows = (
        await session.execute(
            select(Event.id)
            .where(
                Event.confidence >= QUALIFYING_MIN_CONFIDENCE,
                Event.event_type.in_(QUALIFYING_EVENT_TYPES),
                ~select(Insight.id).where(Insight.event_id == Event.id).exists(),
            )
            .order_by(Event.confidence.desc())
            .limit(limit)
        )
    ).all()
    return [str(r[0]) for r in rows]


async def _high_confidence_events(session, limit: int) -> list[str]:
    rows = (
        await session.execute(
            select(Event.id)
            .where(Event.confidence >= 0.8)
            .order_by(Event.confidence.desc())
            .limit(limit)
        )
    ).all()
    return [str(r[0]) for r in rows]


async def main() -> int:
    parser = argparse.ArgumentParser(description="Backfill intelligence via the real agents (#36).")
    parser.add_argument("--insights", type=int, default=10, help="qualifying events to assess")
    parser.add_argument("--alerts", type=int, default=8, help="events to alert-evaluate")
    parser.add_argument("--no-briefing", action="store_true", help="skip the briefing pass")
    parser.add_argument("--no-trends", action="store_true", help="skip the trend pass")
    parser.add_argument("--dry-run", action="store_true", help="report only; no LLM calls / writes")
    args = parser.parse_args()

    init_engine()
    sessionmaker = get_sessionmaker()

    async with sessionmaker() as session:
        insight_ids = await _qualifying_events_without_insight(session, args.insights)
        alert_ids = await _high_confidence_events(session, args.alerts)
        max_published = (
            await session.execute(
                select(func.max(Document.published_at)).where(Document.status == "processed")
            )
        ).scalar_one_or_none()

    run_at = max_published or datetime.now(UTC)
    do_brief = "no" if args.no_briefing else "yes"
    do_trend = "no" if args.no_trends else "yes"
    print(
        f"plan: assess {len(insight_ids)} events, alert-evaluate {len(alert_ids)} events, "
        f"briefing={do_brief}, trends={do_trend} (run_at={run_at.isoformat()})"
    )
    if args.dry_run:
        print("dry-run: no LLM calls or writes made.")
        await dispose_engine()
        return 0

    provider = get_provider(SqlAlchemyLLMCallRecorder(sessionmaker=sessionmaker))
    insights = alerts = trends = 0

    for event_id in insight_ids:
        async with sessionmaker() as session:
            await run_intelligence(provider, session, event_id=event_id)
            await session.commit()
        insights += 1

    for event_id in alert_ids:
        async with sessionmaker() as session:
            result = await run_alert_evaluation(
                provider, session, subject_type="event", subject_id=event_id
            )
            await session.commit()
        alerts += int(result.get("alerts_created", 0)) if isinstance(result, dict) else 0

    if not args.no_briefing:
        async with sessionmaker() as session:
            await run_briefing(
                provider, session, window_start=run_at - timedelta(days=30), window_end=run_at
            )
            await session.commit()

    if not args.no_trends:
        async with sessionmaker() as session:
            result = await run_trend_detection(provider, session, run_at=run_at)
            await session.commit()
        trends = result.get("detections", 0) if isinstance(result, dict) else 0

    print(
        f"done: assessed {insights} events, {alerts} alerts created, "
        f"briefing {'composed' if not args.no_briefing else 'skipped'}, {trends} trends detected."
    )
    await dispose_engine()
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
