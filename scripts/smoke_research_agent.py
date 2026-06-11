"""Live smoke for the research_agent (P3.6) — one REAL chat turn over the corpus.

Pre-authorized single live run (real OpenAI key; a few gpt-5 / gpt-5-mini calls).
Runs ``run_research`` against the live ``pathword`` corpus with the REAL provider,
streaming the answer + emitting resolved citations, then prints:

- the streamed answer (token deltas joined),
- each resolved citation ``{marker, documentId, title, quote}``,
- the ``done`` payload (verificationStatus, finishReason, suggestedQuestions),
- the end-to-end latency (NFR-3 ≤20s),
- the ``llm_calls`` rows for this turn (node / model / reasoning hints / tokens).

Creates a throwaway user + chat_session, runs the turn with the Postgres
checkpointer, then deletes them (the checkpoint thread is left; the weekly prune
job owns orphan cleanup). Run from ``backend/``::

    uv run python -m scripts.smoke_research_agent

Windows note: psycopg's async path (the checkpointer) requires a SelectorEventLoop;
this script sets one explicitly. The Linux containers have no such constraint.
"""

from __future__ import annotations

import asyncio
import selectors
import sys
import time
import uuid
from pathlib import Path

# Make the backend package importable when running from the repo root.
_BACKEND = Path(__file__).resolve().parents[1] / "backend"
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from sqlalchemy import delete, select, text  # noqa: E402
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine  # noqa: E402

from app.agents.checkpointer import checkpointer_cm, ensure_checkpointer_setup  # noqa: E402
from app.agents.research_agent import run_research  # noqa: E402
from app.core.config import get_settings  # noqa: E402
from app.llm.openai_provider import OpenAIProvider  # noqa: E402
from app.llm.provider import SqlAlchemyLLMCallRecorder  # noqa: E402
from app.models.chat import ChatMessage, ChatSession  # noqa: E402
from app.models.llm_call import LLMCall  # noqa: E402
from app.models.user import User  # noqa: E402

QUERY = "What has Marqeta launched recently?"


async def _amain() -> None:
    settings = get_settings()
    if not settings.openai_api_key:
        raise SystemExit("OPENAI_API_KEY not set; cannot run the live smoke.")
    if not settings.database_url:
        raise SystemExit("DATABASE_URL not set; cannot reach the live corpus.")

    # The checkpointer tables (idempotent; the app startup also does this).
    await ensure_checkpointer_setup()

    engine = create_async_engine(settings.database_url, pool_pre_ping=True)
    maker = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)

    trace_id = str(uuid.uuid4())
    # A throwaway user + session for the turn (cleaned up at the end).
    async with maker() as setup_session:
        user = User(
            email=f"smoke-research-{uuid.uuid4()}@pathword.test",
            password_hash="x",
            full_name="Smoke Research User",
            role="analyst",
            is_active=True,
        )
        setup_session.add(user)
        await setup_session.flush()
        session_row = ChatSession(
            user_id=user.id,
            title="Smoke conversation",
            langgraph_thread_id=str(uuid.uuid4()),
        )
        setup_session.add(session_row)
        await setup_session.commit()
        user_id = user.id
        session_id = session_row.id

    recorder = SqlAlchemyLLMCallRecorder(sessionmaker=maker)
    provider = OpenAIProvider(recorder=recorder)

    answer_parts: list[str] = []
    citations: list[object] = []
    done_payload: dict[str, object] = {}
    nodes_seen: list[str] = []

    started = time.perf_counter()
    async with checkpointer_cm() as checkpointer:
        async with maker() as run_session:
            async for event, payload in run_research(
                provider,
                run_session,
                query=QUERY,
                session_id=session_id,
                user_id=user_id,
                checkpointer=checkpointer,
                trace_id=trace_id,
            ):
                if event == "node":
                    nodes_seen.append(payload)
                elif event == "token":
                    answer_parts.append(payload)
                elif event == "citation":
                    citations.append(payload)
                elif event == "done":
                    done_payload = payload
                elif event == "error":
                    print("ERROR EVENT:", payload)
    latency_s = time.perf_counter() - started

    print("\n" + "=" * 78)
    print(f"QUERY: {QUERY}")
    print("=" * 78)
    print("\nNODES (in entry order):", " -> ".join(nodes_seen))
    print("\nSTREAMED ANSWER:\n" + "".join(answer_parts).strip())
    print("\nRESOLVED CITATIONS:")
    for c in citations:
        # ResolvedCitation: marker, chunkId, documentId, title, url, quote.
        print(
            f"  [{c.marker}] doc={c.documentId} title={c.title!r}\n"  # type: ignore[attr-defined]
            f"        quote={c.quote!r}"  # type: ignore[attr-defined]
        )
    if not citations:
        print("  (none)")
    print("\nDONE PAYLOAD:")
    for k, v in done_payload.items():
        print(f"  {k}: {v}")
    print(f"\nEND-TO-END LATENCY: {latency_s:.2f}s  (NFR-3 budget: <=20s)")

    # llm_calls rows for this turn (the recorder coerces the str trace_id via uuid5
    # when it is not a UUID; here we pass a real UUID so it round-trips directly).
    async with maker() as q:
        rows = (
            (
                await q.execute(
                    select(LLMCall)
                    .where(LLMCall.trace_id == uuid.UUID(trace_id))
                    .order_by(LLMCall.created_at)
                )
            )
            .scalars()
            .all()
        )
        print(f"\nLLM_CALLS for this turn ({len(rows)} rows):")
        for r in rows:
            print(
                f"  node={r.node:<24} model={r.model:<12} "
                f"prompt_tok={r.prompt_tokens:<6} completion_tok={r.completion_tokens:<6} "
                f"cost=${float(r.cost_usd):.5f} latency_ms={r.latency_ms}"
            )

    # Confirm the checkpointer tables exist (the smoke just used them).
    async with engine.connect() as c:
        cp = (
            await c.execute(
                text(
                    "SELECT tablename FROM pg_tables WHERE schemaname='public' "
                    "AND tablename LIKE 'checkpoint%' ORDER BY tablename"
                )
            )
        ).scalars().all()
        print("\nCHECKPOINTER TABLES:", cp)

    # Cleanup the throwaway user + session (cascades to chat_messages + citations).
    async with maker() as cleanup:
        await cleanup.execute(delete(ChatMessage).where(ChatMessage.session_id == session_id))
        await cleanup.execute(delete(ChatSession).where(ChatSession.id == session_id))
        await cleanup.execute(delete(User).where(User.id == user_id))
        await cleanup.commit()

    await engine.dispose()


def main() -> None:
    """Run with a SelectorEventLoop (psycopg async requirement on Windows)."""
    asyncio.run(
        _amain(),
        loop_factory=lambda: asyncio.SelectorEventLoop(selectors.SelectSelector()),
    )


if __name__ == "__main__":
    main()
