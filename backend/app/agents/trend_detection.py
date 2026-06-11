"""Pure z-score trend detection — the statistics core of ``trend_agent`` (§4.5).

The detector is deliberately **pure arithmetic over daily document counts**, with no
LLM and no DB: trend existence must be auditable ("z=4.0, 21 docs in the 7-day window
vs a 0.5/day baseline") and free to run on the hourly cron when nothing is trending
(§4.5 *Decision: statistics detect, LLM describes*). The ``trend_agent`` graph builds
the :class:`SignalSeries` list from SQL aggregates (``aggregate_signals``), runs
:func:`detect_signals` here (``detect``), and only then spends a gpt-5-mini call to
*describe* each surviving detection (``describe_trend``).

**Formula (§4.5 / FR-28).** For each signal's daily-count series over the trailing
``baseline_days + window_days`` days (oldest→newest):

    window      = the last ``window_days`` daily counts (the current rolling window)
    baseline    = the ``baseline_days`` daily counts immediately before the window
    velocity    = mean daily count over the window (window_count / window_days)
    z_score     = (velocity − mean(baseline)) / max(pstdev(baseline), STD_FLOOR)

A detection fires when ``z_score >= Z_THRESHOLD`` **and** the window holds at least
``MIN_WINDOW_DOCS`` documents (the ≥5 ``trend_documents`` evidence bar, FR-28 / US-A3).
The baseline standard deviation is floored at :data:`STD_FLOOR` so a flat/sparse
baseline (``pstdev`` near 0) cannot manufacture an enormous z-score from a small bump.
"""

from __future__ import annotations

import statistics
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field

# §4.5 / FR-28 detection defaults (the trend_agent state carries window/baseline_days;
# these are the canonical values it passes in).
WINDOW_DAYS = 7
BASELINE_DAYS = 56
#: Baseline std floor — suppresses false positives on flat/sparse series (§4.5).
STD_FLOOR = 0.5
#: z-score at/above which a velocity change is "statistically significant" (FR-28).
Z_THRESHOLD = 2.0
#: Minimum documents in the current window for a detection (the ≥5 evidence bar).
MIN_WINDOW_DOCS = 5


@dataclass(frozen=True, slots=True)
class SignalSeries:
    """One topic- or competitor-velocity series over the trailing 63 days.

    ``daily_counts`` is ordered oldest→newest and SHOULD span
    ``baseline_days + window_days`` days; the last ``window_days`` entries are the
    current window and the preceding ``baseline_days`` are the baseline. A shorter
    series is tolerated (the baseline slice is simply smaller). ``signal_type`` is
    ``"topic"`` or ``"competitor"`` and ``key`` is the human identifier (topic name /
    competitor slug) used for the trend dedupe key; ``window_document_ids`` are the
    documents published in the window that carry this signal (the evidence trail).
    """

    signal_type: str
    key: str
    daily_counts: Sequence[int]
    window_document_ids: Sequence[uuid.UUID] = field(default_factory=tuple)


@dataclass(frozen=True, slots=True)
class TrendDetection:
    """A signal whose window velocity is a statistically significant spike (§4.5).

    Carries the explainability numbers (``z_score`` / ``window_count`` /
    ``baseline_mean`` / ``baseline_std``) that the audit trail and the
    ``describe_trend`` prompt use, plus the supporting ``document_ids``.
    """

    signal_type: str
    key: str
    z_score: float
    window_count: int
    baseline_mean: float
    baseline_std: float
    document_ids: list[uuid.UUID]


def compute_z(
    daily_counts: Sequence[int],
    *,
    window_days: int = WINDOW_DAYS,
    baseline_days: int = BASELINE_DAYS,
    std_floor: float = STD_FLOOR,
) -> tuple[float, int, float, float]:
    """Return ``(z_score, window_count, baseline_mean, baseline_std)`` for a series.

    See the module docstring for the formula. ``daily_counts`` is oldest→newest; the
    last ``window_days`` are the window and the preceding ``baseline_days`` the
    baseline. With no baseline data the baseline mean is 0 and the std is the floor.
    """
    window = list(daily_counts[-window_days:])
    baseline = list(daily_counts[-(window_days + baseline_days) : -window_days])
    window_count = sum(window)
    velocity = window_count / window_days if window_days else 0.0
    baseline_mean = statistics.fmean(baseline) if baseline else 0.0
    raw_std = statistics.pstdev(baseline) if len(baseline) >= 2 else 0.0
    baseline_std = max(raw_std, std_floor)
    z_score = (velocity - baseline_mean) / baseline_std
    return z_score, window_count, baseline_mean, baseline_std


def detect_signals(
    signals: Sequence[SignalSeries],
    *,
    window_days: int = WINDOW_DAYS,
    baseline_days: int = BASELINE_DAYS,
    std_floor: float = STD_FLOOR,
    z_threshold: float = Z_THRESHOLD,
    min_window_docs: int = MIN_WINDOW_DOCS,
) -> list[TrendDetection]:
    """Return the :class:`TrendDetection`s among ``signals`` clearing both gates.

    A signal is detected iff ``z_score >= z_threshold`` AND its window holds at least
    ``min_window_docs`` documents (§4.5 / FR-28). Detections are returned in
    descending ``z_score`` so the strongest spikes are processed/described first.
    """
    detections: list[TrendDetection] = []
    for s in signals:
        z_score, window_count, baseline_mean, baseline_std = compute_z(
            s.daily_counts,
            window_days=window_days,
            baseline_days=baseline_days,
            std_floor=std_floor,
        )
        if z_score >= z_threshold and window_count >= min_window_docs:
            detections.append(
                TrendDetection(
                    signal_type=s.signal_type,
                    key=s.key,
                    z_score=z_score,
                    window_count=window_count,
                    baseline_mean=baseline_mean,
                    baseline_std=baseline_std,
                    document_ids=list(s.window_document_ids),
                )
            )
    detections.sort(key=lambda d: d.z_score, reverse=True)
    return detections


__all__ = [
    "WINDOW_DAYS",
    "BASELINE_DAYS",
    "STD_FLOOR",
    "Z_THRESHOLD",
    "MIN_WINDOW_DOCS",
    "SignalSeries",
    "TrendDetection",
    "compute_z",
    "detect_signals",
]
