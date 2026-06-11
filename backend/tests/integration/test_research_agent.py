"""Integration tests for the ``research_agent`` RAG graph (P3.6).

These exercise the full conversational RAG graph (rewrite_query → retrieve →
rerank → generate_with_citations → verify_citations → persist, plus the refusal
branch) end to end against a **tiny seeded corpus in ``pathword_test``** with the
:class:`~tests.fakes.fake_provider.FakeLLMProvider` driving every LLM node — no
OpenAI spend. Retrieval is real Postgres hybrid SQL (P3.2); the fake supplies
deterministic pseudo-embeddings for the chunks + the query, and the corpus +
queries are designed so the real **FTS arm** (Postgres ``to_tsvector``) carries the
answer-bearing chunk via shared distinctive keywords — so ranking is deterministic
despite the content-hash (non-semantic) pseudo-embeddings.

The four scenarios mandated by the task:

- **bogus-citation regen → unverified** (the REQUIRED test): the generator emits an
  answer citing a chunk that ``verify_citations`` judges UNSUPPORTED (a quote that is
  not in the cited chunk + a structured verdict ``supported=false``). Asserts exactly
  ONE regeneration happens (``regen_count == 1``) and the offending sentence ships
  flagged ``[unverified]`` (not as a verified citation, and the graph does not loop).
- **happy path**: every citation supported → a verified answer with citations
  persisted and resolvable to the seeded docs.
- **refusal**: a query whose retrieval confidence is below threshold (rerank grades
  all 0 / FTS empty) → the exact refusal string and zero citations.
- **multi-turn**: two turns on one ``session_id`` threaded through a LangGraph
  checkpointer (``MemorySaver``) → the second turn's ``rewrite_query`` sees turn 1's
  context (the checkpointed history is non-empty on entry).

All marked ``@pytest.mark.integration`` (they need the dockerized Postgres for the
hybrid SQL + the ``pathword_test`` schema).
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

import pytest
import pytest_asyncio
from langgraph.checkpoint.memory import MemorySaver
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.research_agent import (
    GENERATE_REASONING_EFFORT,
    MAX_REGEN,
    REWRITE_REASONING_EFFORT,
    VERIFY_REASONING_EFFORT,
    build_research_graph,
    run_research,
)
from app.llm.models import ModelRole
from app.llm.provider import InMemoryLLMCallRecorder, LLMCallContext
from app.models.chat import ChatMessage, ChatSession
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.source import Source
from app.models.user import User
from app.rag.citations import resolve_citations
from tests.fakes.fake_provider import FakeLLMProvider

pytestmark = pytest.mark.integration


# ---------------------------------------------------------------------------
# Tiny deterministic corpus (FTS-anchored so retrieval is deterministic).
# ---------------------------------------------------------------------------

# Each doc has one chunk; the chunk text carries a distinctive keyword the test
# queries on (the FTS arm surfaces it regardless of the random pseudo-embeddings).
_CORPUS: list[dict[str, str]] = [
    {
        "title": "Marqeta Launches RiskPilot Fraud Detection Suite",
        "doc_type": "product_launch",
        "text": (
            "Marqeta launched RiskPilot, a transaction-level fraud detection product, "
            "on April 12 2026. RiskPilot flags suspected card fraud in under fifty "
            "milliseconds using on-device models."
        ),
    },
    {
        "title": "Marqeta Q1 2026 Earnings Call",
        "doc_type": "earnings_call",
        "text": (
            "On its Q1 2026 earnings call Marqeta reported that RiskPilot adoption "
            "drove a notable increase in interchange revenue across its card programs."
        ),
    },
    {
        "title": "Adyen Expands Embedded Payments in Europe",
        "doc_type": "press_release",
        "text": (
            "Adyen announced an expansion of its embedded payments platform across "
            "several European markets, targeting marketplace and platform businesses."
        ),
    },
]


async def _seed_corpus(session: AsyncSession, provider: FakeLLMProvider) -> dict[str, Any]:
    """Insert a source + the tiny corpus (one processed doc + one embedded chunk each).

    Embeddings come from the fake (deterministic, no spend); the ``tsv`` column is
    Postgres-generated from the chunk text, so the FTS arm is real. Returns identity
    handles the tests assert against (the seeded chunk ids/titles by keyword).
    """
    source = Source(name=f"test-src-{uuid.uuid4()}", source_type="mock", source_key="mock")
    session.add(source)
    await session.flush()

    ctx = LLMCallContext(trace_id=str(uuid.uuid4()), agent="research_agent", node="seed")
    chunk_by_title: dict[str, uuid.UUID] = {}
    for i, entry in enumerate(_CORPUS):
        doc = Document(
            source_id=source.id,
            doc_type=entry["doc_type"],
            title=entry["title"],
            url=f"https://mock.pathword.local/doc/{i}",
            published_at=datetime(2026, 4, 12, tzinfo=UTC),
            raw_text=entry["text"],
            # content_hash is CHAR(64) and unique: two uuid4 hex halves -> 64 chars.
            content_hash=f"{uuid.uuid4().hex}{uuid.uuid4().hex}"[:64],
            language="en",
            status="processed",
            is_synthetic=True,
        )
        session.add(doc)
        await session.flush()

        vectors = await provider.embed(texts=[entry["text"]], ctx=ctx, role=ModelRole.EMBEDDING)
        chunk = DocumentChunk(
            document_id=doc.id,
            chunk_index=0,
            text=entry["text"],
            token_count=max(len(entry["text"].split()), 1),
            embedding=vectors[0],
            section_path="Body",
        )
        session.add(chunk)
        await session.flush()
        chunk_by_title[entry["title"]] = chunk.id

    await session.flush()
    return {"source_id": source.id, "chunk_by_title": chunk_by_title}


async def _seed_user_and_session(session: AsyncSession) -> tuple[uuid.UUID, uuid.UUID]:
    """Insert a user + a chat_session and return ``(user_id, session_id)``."""
    user = User(
        email=f"research-{uuid.uuid4()}@pathword.test",
        password_hash="x",  # not exercised by the agent
        full_name="Research Test User",
        role="analyst",
        is_active=True,
    )
    session.add(user)
    await session.flush()

    chat = ChatSession(
        user_id=user.id,
        title="Test conversation",
        langgraph_thread_id=str(uuid.uuid4()),
    )
    session.add(chat)
    await session.flush()
    return user.id, chat.id


# ---------------------------------------------------------------------------
# Fixtures.
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture(loop_scope="session")
async def seeded(db_session: AsyncSession) -> AsyncIterator[dict[str, Any]]:
    """Seed the corpus + a user/session into the per-test transaction.

    Uses a throwaway fake purely to compute the chunk embeddings at seed time; each
    test makes its OWN fake (with its own scripted LLM responses).
    """
    seed_provider = FakeLLMProvider()
    corpus = await _seed_corpus(db_session, seed_provider)
    user_id, session_id = await _seed_user_and_session(db_session)
    yield {"user_id": user_id, "session_id": session_id, **corpus}


# Canned QueryRewrite the fake returns for rewrite_query (keyed agent::node). A
# pass-through query with no extracted filters keeps retrieval broad over the tiny
# corpus (the FTS keyword in the test query is what surfaces the right chunk).
def _rewrite_payload(query: str) -> dict[str, Any]:
    return {
        "standalone_query": query,
        "doc_types": [],
        "competitor_names": [],
        "topics": [],
        "date_from": None,
        "date_to": None,
    }


def _rerank_payload(n: int, *, top_grade: int = 3) -> dict[str, Any]:
    """A RerankResult grading candidate 0 highly and the rest lower (deterministic)."""
    ranking = [{"candidate_index": 0, "relevance": top_grade}]
    ranking += [{"candidate_index": i, "relevance": 1} for i in range(1, n)]
    return {"ranking": ranking}


# ---------------------------------------------------------------------------
# REQUIRED: bogus citation -> one regeneration -> unverified flag.
# ---------------------------------------------------------------------------


async def test_bogus_citation_triggers_regen_then_unverified(
    seeded: dict[str, Any], db_session: AsyncSession
) -> None:
    """A citation the verifier rejects forces ONE regen, then ships the sentence
    flagged ``unverified`` — never as a verified citation, and without looping.

    The generator cites [1] (supported: the quote IS in the RiskPilot chunk) and [2]
    (bogus: the quote is NOT in that chunk), so verify rejects [2]; with 2 factual
    sentences and 1 dropped (0.5 > 0.40 threshold) it requests the single repair. The
    fake returns the SAME draft on the repair (the model fails to fix it), so after
    the one regen the [2] sentence is flagged ``unverified`` (regen_count stays 1)."""
    query = "What fraud detection product did Marqeta launch and how did it affect revenue?"

    # The supported quote MUST be a verbatim substring of the RiskPilot chunk; the
    # bogus quote is plausible prose that does NOT occur in any chunk.
    supported_quote = "RiskPilot flags suspected card fraud in under fifty milliseconds"
    bogus_quote = "RiskPilot reduced chargebacks by exactly forty-two percent worldwide."
    draft = (
        f"Marqeta launched RiskPilot, a fraud detection product [1]. "
        f"It cut industry chargebacks dramatically [2].\n"
        f"QUOTES:\n"
        f"[1] {supported_quote}\n"
        f"[2] {bogus_quote}\n"
    )

    fake = FakeLLMProvider(
        completions={"research_agent::generate_with_citations": draft},
        structured={
            "research_agent::rewrite_query": _rewrite_payload(query),
            "research_agent::rerank": _rerank_payload(len(_CORPUS)),
            # Verdict: [1] supported, [2] NOT supported -> drives the repair + flag.
            "research_agent::verify_citations": {
                "checks": [
                    {"marker": 1, "supported": True, "reason": "stated in the chunk"},
                    {"marker": 2, "supported": False, "reason": "not in the chunk"},
                ]
            },
        },
    )

    graph = build_research_graph(fake, db_session, checkpointer=None)
    state: dict[str, Any] = {
        "session_id": str(seeded["session_id"]),
        "user_id": str(seeded["user_id"]),
        "trace_id": str(uuid.uuid4()),
        "query": query,
        "messages": [],
        "regen_count": 0,
        "errors": [],
    }
    final = await graph.ainvoke(state)

    # Exactly ONE regeneration happened (the single bounded repair), not zero, not a loop.
    assert final["regen_count"] == 1 == MAX_REGEN, final.get("regen_count")

    answer = final["final_answer"]
    # The offending sentence ships flagged unverified...
    assert "[unverified]" in answer, answer
    # ...and is NOT carried as a verified citation: marker [2]'s bogus claim is gone.
    assert "forty-two percent" not in answer
    # The supported sentence survives WITH a (renumbered, dense) citation.
    assert "RiskPilot" in answer
    assert "[1]" in answer

    # verificationStatus is "partial" (a citation was dropped) and the bogus chunk is
    # not persisted as a citation; the supported one is.
    assert final["verification_status"] == "partial"
    assert final["dropped_sentences"] == 1
    resolved = await resolve_citations(db_session, uuid.UUID(final["message_id"]))
    assert len(resolved) == 1, [c.quote for c in resolved]
    # The surviving citation is the SUPPORTED RiskPilot chunk with its verbatim quote.
    assert supported_quote in resolved[0].quote
    assert resolved[0].title == "Marqeta Launches RiskPilot Fraud Detection Suite"


# ---------------------------------------------------------------------------
# Happy path: every citation supported -> verified answer + persisted citations.
# ---------------------------------------------------------------------------


async def test_happy_path_all_supported(seeded: dict[str, Any], db_session: AsyncSession) -> None:
    """Every cited quote is in its chunk and the verifier supports it → a verified
    answer with the citations persisted and resolvable (no regen, no drops)."""
    query = "What fraud detection product did Marqeta launch?"
    supported_quote = "RiskPilot flags suspected card fraud in under fifty milliseconds"
    draft = (
        f"Marqeta launched RiskPilot, a transaction-level fraud detection product [1].\n"
        f"QUOTES:\n"
        f"[1] {supported_quote}\n"
    )
    fake = FakeLLMProvider(
        completions={"research_agent::generate_with_citations": draft},
        structured={
            "research_agent::rewrite_query": _rewrite_payload(query),
            "research_agent::rerank": _rerank_payload(len(_CORPUS)),
            "research_agent::verify_citations": {
                "checks": [{"marker": 1, "supported": True, "reason": "verbatim in chunk"}]
            },
        },
    )

    graph = build_research_graph(fake, db_session, checkpointer=None)
    final = await graph.ainvoke(
        {
            "session_id": str(seeded["session_id"]),
            "user_id": str(seeded["user_id"]),
            "trace_id": str(uuid.uuid4()),
            "query": query,
            "messages": [],
            "regen_count": 0,
            "errors": [],
        }
    )

    assert final["regen_count"] == 0  # no repair needed
    assert final["verification_status"] == "verified"
    assert final["dropped_sentences"] == 0
    assert "[unverified]" not in final["final_answer"]
    assert "[1]" in final["final_answer"]

    resolved = await resolve_citations(db_session, uuid.UUID(final["message_id"]))
    assert len(resolved) == 1
    assert resolved[0].marker == 1
    assert supported_quote in resolved[0].quote
    assert resolved[0].documentId is not None


# ---------------------------------------------------------------------------
# Refusal: low retrieval confidence -> the exact refusal string, zero citations.
# ---------------------------------------------------------------------------


async def test_refusal_on_low_confidence(seeded: dict[str, Any], db_session: AsyncSession) -> None:
    """When rerank grades NO candidate ≥ 2 (low retrieval confidence), the agent
    refuses with the exact §6.5.3 phrase and persists zero citations."""
    query = "What did Marqeta announce about quantum computing partnerships?"
    fake = FakeLLMProvider(
        completions={"research_agent::generate_with_citations": "should not be reached"},
        structured={
            "research_agent::rewrite_query": _rewrite_payload(query),
            # Every candidate graded 0/1 -> no grade ≥ 2 -> refuse after rerank.
            "research_agent::rerank": {
                "ranking": [{"candidate_index": i, "relevance": 0} for i in range(len(_CORPUS))]
            },
        },
    )

    graph = build_research_graph(fake, db_session, checkpointer=None)
    final = await graph.ainvoke(
        {
            "session_id": str(seeded["session_id"]),
            "user_id": str(seeded["user_id"]),
            "trace_id": str(uuid.uuid4()),
            "query": query,
            "messages": [],
            "regen_count": 0,
            "errors": [],
        }
    )

    assert final["refusal"] is True
    assert final["final_answer"].startswith("Not found in monitored sources.")
    assert final["verification_status"] == "verified"  # a refusal is a no-citation verified turn
    resolved = await resolve_citations(db_session, uuid.UUID(final["message_id"]))
    assert resolved == []


# ---------------------------------------------------------------------------
# Empty generation: an empty answer is surfaced as a terminal LLM_UPSTREAM_ERROR,
# NEVER as a verified-empty message and NEVER as a false refusal (P3.6 trust fix).
# ---------------------------------------------------------------------------


async def test_empty_generation_surfaces_error_never_verified_empty(
    seeded: dict[str, Any], db_session: AsyncSession
) -> None:
    """An EMPTY generation (gpt-5 spent its whole budget on hidden reasoning) must
    surface as a terminal ``LLM_UPSTREAM_ERROR`` SSE ``error`` event — never a
    verified-empty answer and never a false "Not found in monitored sources." refusal.

    Retrieval finds the RiskPilot chunk and rerank grades it ≥2 (so the refusal gate is
    NOT what triggers); the fake returns an EMPTY completion for
    ``generate_with_citations``. The ``_generate_impl`` backstop raises
    ``LLMTerminalError`` BEFORE finalize, ``run_research`` translates it to an ``error``
    event and rolls the turn back, so no assistant message is persisted."""
    query = "What fraud detection product did Marqeta launch and how did it affect revenue?"

    fake = FakeLLMProvider(
        # Empty completion for the generate node — the bug's trigger condition.
        completions={"research_agent::generate_with_citations": ""},
        structured={
            "research_agent::rewrite_query": _rewrite_payload(query),
            # Grade the RiskPilot chunk ≥2 so the rerank refusal gate does NOT fire;
            # the empty generation (not a low-confidence refusal) is what we exercise.
            "research_agent::rerank": _rerank_payload(len(_CORPUS)),
            # verify_citations must never be reached (we raise in generate first), but
            # provide a payload so a regression that reaches it fails loudly elsewhere.
            "research_agent::verify_citations": {
                "checks": [{"marker": 1, "supported": True, "reason": "unreached"}]
            },
        },
    )

    events = [
        e
        async for e in run_research(
            fake,
            db_session,
            query=query,
            session_id=str(seeded["session_id"]),
            user_id=str(seeded["user_id"]),
            checkpointer=None,
        )
    ]

    # (1) An ('error', envelope) event with code LLM_UPSTREAM_ERROR is yielded, and NO
    # ('done', ...) event — the turn failed, it did not succeed.
    errors = [payload for ev, payload in events if ev == "error"]
    assert errors, events
    assert errors[0]["error"]["code"] == "LLM_UPSTREAM_ERROR", errors[0]
    assert not any(ev == "done" for ev, _ in events), events

    # (2) NO assistant chat_messages row was persisted (the turn rolled back on the
    # exception path — run_research calls session.rollback()).
    from sqlalchemy import func, select

    count = (
        await db_session.execute(
            select(func.count())
            .select_from(ChatMessage)
            .where(ChatMessage.session_id == seeded["session_id"])
            .where(ChatMessage.role == "assistant")
        )
    ).scalar_one()
    assert count == 0, count

    # (3) Invariant guard: the run NEVER produced a verified message with an empty
    # answer — no verified-empty assistant row exists for the session at all.
    verified_empty = (
        await db_session.execute(
            select(func.count())
            .select_from(ChatMessage)
            .where(ChatMessage.session_id == seeded["session_id"])
            .where(ChatMessage.role == "assistant")
            .where(ChatMessage.content == "")
        )
    ).scalar_one()
    assert verified_empty == 0, verified_empty


# ---------------------------------------------------------------------------
# Multi-turn: the checkpointer threads history so turn 2's rewrite sees turn 1.
# ---------------------------------------------------------------------------


async def test_multi_turn_checkpointer_threads_history(
    seeded: dict[str, Any], db_session: AsyncSession
) -> None:
    """Two turns on one ``session_id`` through a checkpointer: the second turn's
    ``rewrite_query`` sees the first turn's messages (the checkpointed history is
    non-empty on entry), proving multi-turn state persists across turns.

    Uses a ``MemorySaver`` (the Postgres saver's behavior, offline) keyed by
    ``thread_id = session_id``; a spy fake records the conversation history string the
    rewrite node built so we can assert turn 2 saw turn 1."""
    checkpointer = MemorySaver()
    session_id = str(seeded["session_id"])
    user_id = str(seeded["user_id"])

    seen_history: list[str] = []

    class _SpyFake(FakeLLMProvider):
        async def complete_structured(self, *, prompt: str, ctx: LLMCallContext, **kw: Any) -> Any:  # type: ignore[override]
            if ctx.node == "rewrite_query":
                seen_history.append(prompt)
            return await super().complete_structured(prompt=prompt, ctx=ctx, **kw)

    def _make_fake(query: str, quote: str, draft: str) -> _SpyFake:
        return _SpyFake(
            completions={"research_agent::generate_with_citations": draft},
            structured={
                "research_agent::rewrite_query": _rewrite_payload(query),
                "research_agent::rerank": _rerank_payload(len(_CORPUS)),
                "research_agent::verify_citations": {
                    "checks": [{"marker": 1, "supported": True, "reason": "ok"}]
                },
            },
        )

    q1 = "What fraud detection product did Marqeta launch?"
    quote = "RiskPilot flags suspected card fraud in under fifty milliseconds"
    draft1 = f"Marqeta launched RiskPilot [1].\nQUOTES:\n[1] {quote}\n"
    events1 = [
        e
        async for e in run_research(
            _make_fake(q1, quote, draft1),
            db_session,
            query=q1,
            session_id=session_id,
            user_id=user_id,
            checkpointer=checkpointer,
        )
    ]
    # Turn 1 streamed tokens, a citation, and a terminal done.
    assert any(ev == "node" for ev, _ in events1)
    assert any(ev == "token" for ev, _ in events1)
    assert any(ev == "citation" for ev, _ in events1)
    done1 = [p for ev, p in events1 if ev == "done"]
    assert done1 and done1[0]["verificationStatus"] == "verified"

    # Turn 2 on the SAME session/thread.
    q2 = "How did it affect revenue?"  # "it" resolves only via turn-1 history
    draft2 = f"RiskPilot adoption increased interchange revenue [1].\nQUOTES:\n[1] {quote}\n"
    events2 = [
        e
        async for e in run_research(
            _make_fake(q2, quote, draft2),
            db_session,
            query=q2,
            session_id=session_id,
            user_id=user_id,
            checkpointer=checkpointer,
        )
    ]
    done2 = [p for ev, p in events2 if ev == "done"]
    assert done2, events2

    # The KEY assertion: turn 2's rewrite_query prompt CONTAINED turn 1's exchange
    # (the checkpointer threaded the history into the graph state). Turn 1's rewrite
    # saw an empty history; turn 2's saw the turn-1 question + answer.
    assert len(seen_history) == 2, seen_history
    assert "(none)" in seen_history[0]  # turn 1: empty history
    assert q1 in seen_history[1], seen_history[1]  # turn 2: sees turn-1 user message
    assert "RiskPilot" in seen_history[1]  # turn 2: sees turn-1 assistant answer

    # Two assistant messages persisted for the session.
    from sqlalchemy import func, select

    count = (
        await db_session.execute(
            select(func.count())
            .select_from(ChatMessage)
            .where(ChatMessage.session_id == seeded["session_id"])
            .where(ChatMessage.role == "assistant")
        )
    ).scalar_one()
    assert count == 2


# ---------------------------------------------------------------------------
# llm_calls attribution: the four nodes record with their reasoning_efforts.
# ---------------------------------------------------------------------------


async def test_streamed_run_records_llm_calls(
    seeded: dict[str, Any], db_session: AsyncSession
) -> None:
    """A streamed happy-path run records llm_calls for rewrite/retrieve/rerank/
    generate/verify and passes the tuned reasoning_efforts to the fake."""
    query = "What fraud detection product did Marqeta launch?"
    quote = "RiskPilot flags suspected card fraud in under fifty milliseconds"
    draft = f"Marqeta launched RiskPilot [1].\nQUOTES:\n[1] {quote}\n"
    recorder = InMemoryLLMCallRecorder()
    fake = FakeLLMProvider(
        recorder=recorder,
        completions={"research_agent::generate_with_citations": draft},
        structured={
            "research_agent::rewrite_query": _rewrite_payload(query),
            "research_agent::rerank": _rerank_payload(len(_CORPUS)),
            "research_agent::verify_citations": {
                "checks": [{"marker": 1, "supported": True, "reason": "ok"}]
            },
        },
    )

    events = [
        e
        async for e in run_research(
            fake,
            db_session,
            query=query,
            session_id=str(seeded["session_id"]),
            user_id=str(seeded["user_id"]),
            checkpointer=None,
        )
    ]
    assert any(ev == "done" for ev, _ in events)

    nodes = {r.node for r in recorder.records}
    expected_nodes = {
        "rewrite_query",
        "retrieve",
        "rerank",
        "generate_with_citations",
        "verify_citations",
    }
    assert expected_nodes <= nodes, nodes
    # The tuned reasoning_efforts reached the provider (the §6.3.3 / §4.2 / P3.6 latency
    # levers). Asserted against the module constants so a re-tune updates in one place.
    assert (
        fake.reasoning_effort_seen[("research_agent", "rewrite_query")]
        == REWRITE_REASONING_EFFORT
        == "minimal"
    )
    assert (
        fake.reasoning_effort_seen[("research_agent", "generate_with_citations")]
        == GENERATE_REASONING_EFFORT
        == "minimal"
    )
    assert (
        fake.reasoning_effort_seen[("research_agent", "verify_citations")]
        == VERIFY_REASONING_EFFORT
        == "low"
    )
