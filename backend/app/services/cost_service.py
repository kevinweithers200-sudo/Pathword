"""LLM cost & usage aggregation over ``llm_calls`` (§7.8.4 / FR-34).

Three GROUP BY rollups (by agent, by model, by ``created_at::date``) plus the
window totals, over a ``[from, to]`` window. Pure SQL aggregation — no LLM calls.
The §7.8.4 60-second Redis cache is deferred (a perf optimization, not
correctness); the aggregates are small by construction and computed live here.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

from sqlalchemy import ColumnElement, Date, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.llm_call import LLMCall


@dataclass(frozen=True)
class UsageTotals:
    """Aggregate call/token/cost counters for a window or a single group."""

    calls: int
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float


@dataclass(frozen=True)
class UsageBucket(UsageTotals):
    """One GROUP BY row: ``key`` is the agent name, model name, or ISO day."""

    key: str


@dataclass(frozen=True)
class CostRollup:
    """The full §7.8.4 rollup over a window."""

    totals: UsageTotals
    by_agent: list[UsageBucket]
    by_model: list[UsageBucket]
    by_day: list[UsageBucket]


def _aggregates() -> tuple[Any, Any, Any, Any]:
    """``(count, sum(prompt), sum(completion), sum(cost))`` — sums coalesced to 0."""
    return (
        func.count(),
        func.coalesce(func.sum(LLMCall.prompt_tokens), 0),
        func.coalesce(func.sum(LLMCall.completion_tokens), 0),
        func.coalesce(func.sum(LLMCall.cost_usd), 0),
    )


async def _grouped(
    session: AsyncSession,
    key_col: Any,  # an InstrumentedAttribute or a cast expression — both column-like.
    window: tuple[ColumnElement[bool], ...],
    *,
    order_by_cost: bool,
) -> list[UsageBucket]:
    """Run one keyed aggregate; order by cost desc (agent/model) or key asc (day)."""
    count_c, prompt_c, completion_c, cost_c = _aggregates()
    stmt = select(key_col, count_c, prompt_c, completion_c, cost_c).where(*window).group_by(key_col)
    stmt = stmt.order_by(cost_c.desc()) if order_by_cost else stmt.order_by(key_col.asc())
    rows = (await session.execute(stmt)).all()
    return [
        UsageBucket(
            key=str(key),
            calls=int(calls),
            prompt_tokens=int(prompt),
            completion_tokens=int(completion),
            cost_usd=float(cost),
        )
        for key, calls, prompt, completion, cost in rows
    ]


async def compute_llm_usage(
    session: AsyncSession, from_dt: datetime, to_dt: datetime
) -> CostRollup:
    """Aggregate ``llm_calls`` over ``[from_dt, to_dt]`` (inclusive) — §7.8.4."""
    window: tuple[ColumnElement[bool], ...] = (
        LLMCall.created_at >= from_dt,
        LLMCall.created_at <= to_dt,
    )
    count_c, prompt_c, completion_c, cost_c = _aggregates()
    total_row = (
        await session.execute(select(count_c, prompt_c, completion_c, cost_c).where(*window))
    ).one()
    totals = UsageTotals(
        calls=int(total_row[0]),
        prompt_tokens=int(total_row[1]),
        completion_tokens=int(total_row[2]),
        cost_usd=float(total_row[3]),
    )
    return CostRollup(
        totals=totals,
        by_agent=await _grouped(session, LLMCall.agent, window, order_by_cost=True),
        by_model=await _grouped(session, LLMCall.model, window, order_by_cost=True),
        by_day=await _grouped(session, LLMCall.created_at.cast(Date), window, order_by_cost=False),
    )
