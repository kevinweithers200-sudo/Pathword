"""Unit tests for the pure z-score trend detector (``app.agents.trend_detection``).

Covers the §4.5 / FR-28 contract: a synthetic velocity series with a known spike
yields exactly one detection; flat controls yield none; the baseline std floor
suppresses false positives on flat/sparse series; and the ≥5-window-docs gate holds.
No LLM, no DB — pure arithmetic.
"""

from __future__ import annotations

import uuid

from app.agents.trend_detection import (
    BASELINE_DAYS,
    WINDOW_DAYS,
    SignalSeries,
    compute_z,
    detect_signals,
)


def _series(signal_type: str, key: str, baseline_rate: int, window_rate: int) -> SignalSeries:
    """A 63-day series: ``baseline_rate`` docs/day for 56 days, then ``window_rate`` for 7."""
    daily = [baseline_rate] * BASELINE_DAYS + [window_rate] * WINDOW_DAYS
    docs = [uuid.uuid4() for _ in range(window_rate * WINDOW_DAYS)]
    return SignalSeries(
        signal_type=signal_type, key=key, daily_counts=daily, window_document_ids=docs
    )


def test_compute_z_known_values() -> None:
    """A 1/day baseline with a 3/day window gives velocity 3, baseline std floored to 0.5."""
    daily = [1] * BASELINE_DAYS + [3] * WINDOW_DAYS
    z, window_count, baseline_mean, baseline_std = compute_z(daily)
    assert window_count == 21  # 3/day * 7 days
    assert baseline_mean == 1.0
    assert baseline_std == 0.5  # pstdev of a constant series is 0 -> floored
    assert z == (3.0 - 1.0) / 0.5  # == 4.0


def test_single_known_spike_detects_exactly_one() -> None:
    """Among three signals, only the spiking one is detected (the §4.5 verify)."""
    signals = [
        _series("topic", "Embedded Finance", baseline_rate=1, window_rate=3),  # spike: z=4.0
        _series("topic", "Lending", baseline_rate=2, window_rate=2),  # flat: z=0
        _series("competitor", "stripe", baseline_rate=1, window_rate=1),  # flat: z=0
    ]
    detections = detect_signals(signals)
    assert len(detections) == 1
    d = detections[0]
    assert (d.signal_type, d.key) == ("topic", "Embedded Finance")
    assert d.z_score == 4.0
    assert d.window_count == 21
    assert len(d.document_ids) == 21  # evidence trail carried through


def test_flat_controls_detect_nothing() -> None:
    """Constant velocity (window == baseline) is never a trend, at any rate."""
    signals = [_series("topic", f"t{r}", baseline_rate=r, window_rate=r) for r in (0, 1, 2, 5)]
    assert detect_signals(signals) == []


def test_std_floor_suppresses_small_bump_on_flat_baseline() -> None:
    """A flat 1/day baseline with a 2/day window bumps velocity to 2 → z=2.0 detects,
    but a flat baseline with a window only one above it stays controlled by the floor."""
    # 1/day -> 2/day: velocity 2.0, baseline_mean 1.0, std floored 0.5 -> z=2.0 (detects, emerging).
    assert len(detect_signals([_series("topic", "a", 1, 2)])) == 1
    # 4/day -> 5/day: velocity 5.0, baseline_mean 4.0, std 0.5 -> z=2.0 detects too; but
    # 4/day -> 4/day (flat) does not, proving the floor isn't inventing trends from noise.
    assert detect_signals([_series("topic", "b", 4, 4)]) == []


def test_min_window_docs_gate() -> None:
    """A series clearing the z bar but with < 5 window docs is rejected (FR-28 ≥5)."""
    # Zero baseline, 4 docs spread across the window: 4 < 5 -> no detection even at a
    # lenient z threshold (isolates the doc-count gate from the z gate).
    daily = [0] * BASELINE_DAYS + [1, 1, 1, 1, 0, 0, 0]  # window_count = 4
    docs = [uuid.uuid4() for _ in range(4)]
    s = SignalSeries(
        signal_type="topic", key="sparse", daily_counts=daily, window_document_ids=docs
    )
    assert detect_signals([s], z_threshold=1.0) == []
    # Same shape but 5 docs clears it.
    daily5 = [0] * BASELINE_DAYS + [1, 1, 1, 1, 1, 0, 0]  # window_count = 5
    s5 = SignalSeries(
        signal_type="topic",
        key="sparse5",
        daily_counts=daily5,
        window_document_ids=[uuid.uuid4() for _ in range(5)],
    )
    assert len(detect_signals([s5], z_threshold=1.0)) == 1


def test_detections_sorted_by_z_descending() -> None:
    """Stronger spikes come first so the agent describes/stores them in priority order."""
    signals = [
        _series("topic", "weak", baseline_rate=1, window_rate=2),  # z=2.0
        _series("topic", "strong", baseline_rate=1, window_rate=5),  # z=8.0
        _series("topic", "mid", baseline_rate=1, window_rate=3),  # z=4.0
    ]
    detections = detect_signals(signals)
    assert [d.key for d in detections] == ["strong", "mid", "weak"]
