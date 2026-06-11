"""Unit tests for the model/price registry (:mod:`app.llm.models`).

Pure unit tests — no DB, no OpenAI. They lock the role->model mapping, the
embedding dimensionality, and the cost arithmetic that drives
``llm_calls.cost_usd``.
"""

from __future__ import annotations

import pytest

from app.llm.models import (
    EMBEDDING_DIMENSIONS,
    MODEL_REGISTRY,
    PRICE_TABLE,
    ModelRole,
    compute_cost_usd,
    resolve_model,
)


def test_every_role_resolves_to_expected_model() -> None:
    """resolve_model maps each role to the model pinned in §3.7 / §4."""
    expected = {
        ModelRole.SYNTHESIS: "gpt-5",
        ModelRole.EXTRACTION: "gpt-5-mini",
        ModelRole.CLASSIFICATION: "gpt-5-mini",
        ModelRole.SUMMARIZATION: "gpt-5-mini",
        ModelRole.RERANK: "gpt-5-mini",
        ModelRole.EMBEDDING: "text-embedding-3-small",
    }
    for role, model in expected.items():
        assert resolve_model(role) == model
    # The registry covers exactly the enum — no orphan roles, no extras.
    assert set(MODEL_REGISTRY) == set(ModelRole)


def test_embedding_dimensions_is_1536() -> None:
    assert EMBEDDING_DIMENSIONS == 1536


def test_every_registered_model_has_a_price() -> None:
    """Every model a role can resolve to must be priceable."""
    for model in MODEL_REGISTRY.values():
        assert model in PRICE_TABLE, f"{model} missing from PRICE_TABLE"


def test_compute_cost_usd_matches_price_table() -> None:
    """gpt-5-mini at $0.25/1M in, $2.00/1M out: 1M+1M => 0.25 + 2.00."""
    cost = compute_cost_usd("gpt-5-mini", prompt_tokens=1_000_000, completion_tokens=1_000_000)
    assert cost == pytest.approx(2.25)


def test_compute_cost_usd_example_row() -> None:
    """The §12.5 example llm_calls row: 1812 in + 384 out on gpt-5-mini."""
    cost = compute_cost_usd("gpt-5-mini", prompt_tokens=1812, completion_tokens=384)
    expected = 1812 / 1_000_000 * 0.25 + 384 / 1_000_000 * 2.00
    assert cost == pytest.approx(expected)
    # The plan rounds this to 0.001221 in Numeric(10,6).
    assert round(cost, 6) == 0.001221


def test_compute_cost_usd_embedding_has_no_output_cost() -> None:
    """Embeddings bill only input tokens (output rate is 0)."""
    cost = compute_cost_usd(
        "text-embedding-3-small", prompt_tokens=1_000_000, completion_tokens=0
    )
    assert cost == pytest.approx(0.02)


def test_compute_cost_usd_unknown_model_is_zero_not_error() -> None:
    """Unknown models price at 0 — telemetry must never fail a user request."""
    assert compute_cost_usd("nonexistent-model", 1000, 1000) == 0.0


def test_model_role_is_str_enum() -> None:
    """ModelRole is a StrEnum so its members compare/serialize as their value."""
    assert ModelRole.EXTRACTION == "extraction"
    assert f"{ModelRole.SYNTHESIS}" == "synthesis"
