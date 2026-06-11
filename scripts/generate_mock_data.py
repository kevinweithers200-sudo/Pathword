"""Deterministic synthetic-corpus generator for Pathword (Phase 2, P2.1).

Produces ~150 JSON documents matching the spine schema

    {id, doc_type, source_name, title, url, published_at,
     competitor_name?, body_markdown, is_synthetic: true}

written FLAT to ``data/mock/`` (the ``data/mock/*.json`` layout that
``MockSourceConnector`` streams), plus ``manifest.json`` (counts +
per-file sha256 + planted-trend / near-duplicate metadata) and a
``GROUND_TRUTH.json`` sidecar (per-doc known topics / events / mentioned
competitors for later evaluation tasks).

Design goals (see docs/superpowers/plans/2026-06-10-market-intelligence-platform-mvp.md):

  * Deterministic: a single ``random.Random(seed)`` drives EVERY choice,
    ids are the readable ``doc-mock-NNNN`` form in generation order, and
    re-running with the same seed overwrites byte-identically. Stale
    ``*.json`` files are pruned at the start of every run.
  * Real textual variety: vocabulary banks (products, execs, dollar
    amounts, regulators, partners, metrics) are composed so no two docs
    read identically. This is the point of the task, NOT 150 templated
    near-duplicates.
  * Per-doc_type body structure the Phase-3 chunker keys on (§6.1.3):
      - earnings_call          -> ``**Name — Title:**`` speaker turns
      - regulatory_announcement-> ``## 1.`` numbered clauses + Section N
      - press_release / product_launch / news_article -> headings + paras,
        press_release ending in an ``About `` boilerplate paragraph.
  * Controlled noise (Phase 2 risk table): ~10% docs with no competitor,
    exactly 3 near-duplicate story clusters, several event-free filler
    articles.
  * Planted trend spikes (Phase 4 risk table): concentrated
    (topic, time-window) clusters so the z-score trend_agent has real
    spikes to find. Documented in the manifest under ``planted_trends``.

Stdlib only (random, hashlib, json, argparse, pathlib, datetime, re) — no
backend imports, no third-party deps — so it runs outside the backend venv.

Usage::

    uv --project backend run python scripts/generate_mock_data.py --count 150 --seed 42
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

# ---------------------------------------------------------------------------
# Canonical facts (use EXACTLY — sourced from the plan & scripts/seed.py)
# ---------------------------------------------------------------------------

COMPETITORS: list[tuple[str, str]] = [
    ("Stripe", "stripe"),
    ("Block", "block"),
    ("Chime", "chime"),
    ("SoFi", "sofi"),
    ("Marqeta", "marqeta"),
    ("Plaid", "plaid"),
    ("Adyen", "adyen"),
    ("Nubank", "nubank"),
    ("Green Dot", "green-dot"),
    ("Cross River", "cross-river"),
]
COMPETITOR_BY_NAME: dict[str, str] = dict(COMPETITORS)

TOPICS: list[str] = [
    "AI",
    "Lending",
    "Payments",
    "Embedded Finance",
    "Partnerships",
    "Regulation",
    "Fraud Detection",
    "Digital Banking",
    "Crypto",
    "BaaS",
]

EVENT_TYPES: list[str] = [
    "product_launch",
    "acquisition",
    "partnership",
    "charter_approval",
    "ai_announcement",
    "funding",
    "regulatory_action",
    "executive_change",
    "market_entry",
]

DOC_TYPES: list[str] = [
    "press_release",
    "news_article",
    "regulatory_announcement",
    "earnings_call",
    "product_launch",
]

# Exact distribution for the canonical 150-doc corpus (sums to 150).
BASE_COUNTS: dict[str, int] = {
    "press_release": 50,
    "news_article": 40,
    "regulatory_announcement": 20,
    "earnings_call": 15,
    "product_launch": 25,
}

# 6-month window (inclusive start, inclusive end) — UTC.
WINDOW_START = datetime(2025, 12, 10, tzinfo=UTC)
WINDOW_END = datetime(2026, 6, 10, tzinfo=UTC)

# Planted spike definitions — used by both plan_specs() and
# _planted_trend_meta() so the planned bounds are always in sync.
PLANTED_SPIKES: list[dict] = [
    {
        "name": "ai_fraud_feb_mar_2026",
        "topics": ["AI", "Fraud Detection"],
        "lo": datetime(2026, 2, 1, tzinfo=UTC),
        "hi": datetime(2026, 3, 31, 23, 59, 59, tzinfo=UTC),
    },
    {
        "name": "embedded_baas_apr_may_2026",
        "topics": ["Embedded Finance", "BaaS"],
        "lo": datetime(2026, 4, 1, tzinfo=UTC),
        "hi": datetime(2026, 5, 31, 23, 59, 59, tzinfo=UTC),
    },
]

# Regulators (used as source_name for regulatory_announcement and as
# entities sprinkled into prose).
REGULATORS: list[tuple[str, str]] = [
    ("Office of the Comptroller of the Currency", "occ"),
    ("Consumer Financial Protection Bureau", "cfpb"),
    ("Federal Deposit Insurance Corporation", "fdic"),
    ("Federal Reserve", "federal-reserve"),
    ("New York Department of Financial Services", "nydfs"),
]

# ---------------------------------------------------------------------------
# Vocabulary banks — composed so no two docs read identically.
# ---------------------------------------------------------------------------

# Product-name fragments: a prefix + a noun yields a plausible product name.
PRODUCT_PREFIXES = [
    "Risk",
    "Flow",
    "Ledger",
    "Pulse",
    "Atlas",
    "Beacon",
    "Forge",
    "Nimbus",
    "Quanta",
    "Sentinel",
    "Helix",
    "Cobalt",
    "Vertex",
    "Lumen",
    "Aperture",
    "Catalyst",
    "Orbit",
    "Summit",
    "Keystone",
    "Drift",
]
PRODUCT_SUFFIXES = [
    "Pilot",
    "Core",
    "Connect",
    "Rails",
    "Guard",
    "Engine",
    "Suite",
    "Hub",
    "Edge",
    "Flow",
    "Grid",
    "Stack",
    "Bridge",
    "Vault",
    "Mesh",
    "Layer",
]

# Executive names + titles (first/last pools combine into varied full names).
FIRST_NAMES = [
    "Maya",
    "Devon",
    "Priya",
    "Carlos",
    "Hannah",
    "Wei",
    "Olivia",
    "Marcus",
    "Sofia",
    "Liam",
    "Aisha",
    "Noah",
    "Lena",
    "Diego",
    "Ingrid",
    "Tomás",
    "Yara",
    "Felix",
    "Nadia",
    "Quentin",
    "Bianca",
    "Ravi",
    "Elena",
    "Hugo",
    "Simone",
    "Mateo",
    "Greta",
    "Idris",
    "Camila",
    "Anders",
]
LAST_NAMES = [
    "Okafor",
    "Reyes",
    "Patel",
    "Nakamura",
    "Brandt",
    "Sullivan",
    "Castellano",
    "Adebayo",
    "Lindqvist",
    "Moreau",
    "Vasquez",
    "Chen",
    "Whitfield",
    "Kozlov",
    "Mensah",
    "Halloran",
    "Bianchi",
    "Farrell",
    "Dubois",
    "Iqbal",
    "Hoffmann",
    "Sandoval",
    "Delgado",
    "Novak",
    "Pereira",
    "Strand",
    "Aldridge",
    "Quintero",
    "Voss",
    "Marchetti",
]
EXEC_TITLES = [
    "Chief Executive Officer",
    "Chief Financial Officer",
    "Chief Product Officer",
    "Chief Technology Officer",
    "Chief Risk Officer",
    "President of Payments",
    "Head of Embedded Finance",
    "SVP of Engineering",
    "VP of Product",
    "Chief Operating Officer",
]
ANALYST_FIRMS = [
    "Meridian Securities",
    "Harborline Research",
    "Crestmont Partners",
    "Pinebridge Equity",
    "Northgate Capital",
    "Sequoia Lane Advisors",
    "Brightwater Analytics",
    "Castlegate Research",
]

# Partner / counterparty company names (deliberately NOT the 10 competitors).
PARTNER_COMPANIES = [
    "Acorn Retail Group",
    "Vantage Mobility",
    "Brightside Health",
    "Lumora Telecom",
    "Hearthstone Bancorp",
    "Cardinal Freight",
    "Meadowbrook Insurance",
    "Tideline Logistics",
    "Oakhurst University",
    "Ferncliff Energy",
    "Solstice Hospitality",
    "Riverstone Manufacturing",
    "Beacon Hill Credit Union",
    "Quillpoint Software",
    "Marisol Foods",
    "Granite Peak Outfitters",
    "Halcyon Mobility",
    "Westbrook Pharmacy Group",
]

# News outlets (source_name for news_article).
NEWS_OUTLETS: list[tuple[str, str]] = [
    ("FinTech Ledger", "fintech-ledger"),
    ("The Payments Wire", "payments-wire"),
    ("Capital Beat", "capital-beat"),
    ("Banking Frontier", "banking-frontier"),
    ("MoneyStack Daily", "moneystack-daily"),
    ("The Settlement", "the-settlement"),
    ("Ledger & Loom", "ledger-and-loom"),
]

CITIES = [
    "San Francisco",
    "New York",
    "London",
    "Austin",
    "Toronto",
    "São Paulo",
    "Singapore",
    "Dublin",
    "Atlanta",
    "Amsterdam",
    "Chicago",
    "Miami",
]

# Per-topic prose fragments: a phrase that *mentions* the topic so the
# extractor has real signal in the body, plus a capability noun.
TOPIC_PHRASES: dict[str, list[str]] = {
    "AI": [
        "a machine-learning model trained on billions of transactions",
        "generative-AI copilots embedded in the merchant dashboard",
        "an in-house large-language-model assistant for support agents",
        "real-time AI scoring that adapts to spending patterns",
    ],
    "Lending": [
        "a working-capital lending product underwritten in seconds",
        "instant credit lines for small-business customers",
        "an embedded buy-now-pay-later financing option at checkout",
        "automated underwriting that widens credit access",
    ],
    "Payments": [
        "sub-second settlement across the card network",
        "account-to-account payment rails with lower interchange",
        "a unified checkout that spans cards, wallets, and bank transfers",
        "cross-border payouts in nineteen currencies",
    ],
    "Embedded Finance": [
        "embedded-finance APIs that let any platform offer banking",
        "white-label accounts software partners can ship in a week",
        "embedded payment and lending modules for vertical SaaS",
        "a banking-as-a-service layer exposed through a single API",
    ],
    "Partnerships": [
        "a multi-year commercial partnership",
        "a co-development agreement",
        "a distribution alliance reaching millions of end users",
        "a strategic integration partnership",
    ],
    "Regulation": [
        "expanded compliance controls aligned to new supervisory guidance",
        "enhanced consumer-protection disclosures",
        "a strengthened anti-money-laundering program",
        "updated capital and liquidity reporting",
    ],
    "Fraud Detection": [
        "a transaction-level fraud-detection suite",
        "behavioral-biometrics signals that flag account takeover",
        "a real-time risk engine that blocks synthetic-identity fraud",
        "graph-based detection of organized fraud rings",
    ],
    "Digital Banking": [
        "a redesigned mobile banking experience",
        "high-yield digital savings accounts",
        "fee-free early direct-deposit features",
        "a fully digital account-opening flow",
    ],
    "Crypto": [
        "stablecoin settlement for merchant payouts",
        "regulated custody for digital assets",
        "on-chain payment acceptance for select merchants",
        "a tokenized-deposit pilot",
    ],
    "BaaS": [
        "a banking-as-a-service platform for non-bank brands",
        "sponsor-bank infrastructure with built-in compliance tooling",
        "BaaS program-management tools for fintech partners",
        "ledger-and-compliance primitives offered as a service",
    ],
}

# Metric fragments (composed with a number at render time).
METRIC_TEMPLATES = [
    "processed {amount} in total payment volume",
    "grew active accounts to {count}",
    "reduced fraud losses by {pct}",
    "cut settlement times by {pct}",
    "served {count} small-business customers",
    "expanded gross margin by {pct}",
    "lowered chargeback rates by {pct}",
    "increased revenue {pct} year over year",
]

DATELINE_MONTHS = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]


# ---------------------------------------------------------------------------
# Spec model — one per planned document, rendered into the spine schema.
# ---------------------------------------------------------------------------


@dataclass
class DocSpec:
    """A planned document before prose rendering."""

    index: int
    doc_type: str
    competitor_name: str | None
    published_at: datetime
    topics: list[str]
    event_type: str | None  # None => event-free filler
    # near-duplicate clustering: docs sharing a cluster_id describe the SAME
    # underlying event with different wording (for dedup / RRF testing).
    cluster_id: str | None = None
    # Pre-rolled canonical event facts (product, partner, target, amount, ...).
    # Cluster members share ONE dict so all members describe the same event;
    # for non-cluster docs it is rolled per-doc in render_spec so the title and
    # body agree. None only for event-free filler.
    fixed_event: dict | None = None
    # marks the doc as part of a deliberately planted topic spike.
    planted_spike: str | None = None
    is_filler: bool = False
    # rendered fields (filled by render()).
    title: str = ""
    source_name: str = ""
    source_slug: str = ""
    url: str = ""
    body_markdown: str = ""
    events: list[dict] = field(default_factory=list)
    competitors_mentioned: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Small deterministic helpers.
# ---------------------------------------------------------------------------


def slugify(text: str, max_len: int = 50) -> str:
    """Kebab-case slug, truncated to ~max_len chars on a word boundary."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", "-", text).strip("-")
    if len(text) <= max_len:
        return text
    cut = text[:max_len].rsplit("-", 1)[0]
    return cut or text[:max_len]


def iso_z(dt: datetime) -> str:
    """ISO-8601 with a trailing Z (UTC), no microseconds."""
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def dateline(rng: random.Random, dt: datetime) -> str:
    city = rng.choice(CITIES)
    return f"{city.upper()}, {DATELINE_MONTHS[dt.month - 1]} {dt.day}, {dt.year}"


def full_name(rng: random.Random) -> str:
    return f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"


def article_for(word: str) -> str:
    """Indefinite article agreeing with the following word's leading sound.
    Handles the corpus's only vowel-initial topic ('AI', read 'an A-I')."""
    return "an" if word[:1].upper() in "AEIOU" else "a"


def product_name(rng: random.Random) -> str:
    return f"{rng.choice(PRODUCT_PREFIXES)}{rng.choice(PRODUCT_SUFFIXES)}"


def dollar_amount(rng: random.Random, small: bool = False) -> str:
    if small:
        return f"${rng.randint(5, 95)} million"
    choice = rng.random()
    if choice < 0.5:
        return f"${rng.randint(50, 950)} million"
    return f"${rng.randint(1, 9)}.{rng.randint(0, 9)} billion"


def metric_clause(rng: random.Random) -> str:
    tpl = rng.choice(METRIC_TEMPLATES)
    return tpl.format(
        amount=dollar_amount(rng),
        count=f"{rng.randint(2, 48)} million",
        pct=f"{rng.randint(8, 47)}%",
    )


def topic_phrase(rng: random.Random, topic: str) -> str:
    return rng.choice(TOPIC_PHRASES[topic])


# ---------------------------------------------------------------------------
# Event summaries — encode the event in prose AND return ground-truth payload.
# ---------------------------------------------------------------------------


def roll_event_facts(rng: random.Random, event_type: str, topics: list[str]) -> dict:
    """Pre-roll the load-bearing facts of an event ONCE.

    Cluster members share a single facts dict (so they describe the same
    underlying event); the title and body of a doc both read from this dict
    so they always agree. Only the connective wording varies per render call.
    """
    headline_topic = topics[0]
    return {
        "event_type": event_type,
        "product": product_name(rng),
        "capability": topic_phrase(rng, headline_topic),
        "ai_capability": topic_phrase(rng, "AI"),
        "partner": rng.choice(PARTNER_COMPANIES),
        "target": rng.choice(PARTNER_COMPANIES),
        "amount": dollar_amount(rng),
        "lead_investor": rng.choice(ANALYST_FIRMS),
        "exec_name": full_name(rng),
        "exec_title": rng.choice(EXEC_TITLES),
        "regulator": rng.choice(REGULATORS)[0],
        "city": rng.choice(CITIES),
        "headline_topic": headline_topic,
    }


def build_event(
    rng: random.Random,
    facts: dict,
    competitor: str | None,
) -> tuple[str, dict, list[str]]:
    """Compose (prose_sentence, ground_truth_event, extra_mentions) from
    pre-rolled `facts`. Load-bearing entities come from `facts` (stable across
    cluster members); `rng` only varies the surrounding phrasing."""
    event_type = facts["event_type"]
    actor = competitor or "The company"
    # `mid_actor` reads naturally when the actor appears mid-sentence (e.g.
    # in a regulator clause) and no competitor is named.
    mid_actor = competitor or "the institution"
    extra: list[str] = []
    prod = facts["product"]
    cap = facts["capability"]
    amount = facts["amount"]
    reg_name = facts["regulator"]

    if event_type == "product_launch":
        verb = rng.choice(["today launched", "introduced", "rolled out", "began offering"])
        prose = f"{actor} {verb} {prod}, {cap}."
        payload = {"product": prod, "capability": cap}
        summary = f"{actor} launched {prod}, {cap}."
    elif event_type == "acquisition":
        target = facts["target"]
        extra.append(target)
        verb = rng.choice(
            ["has agreed to acquire", "will acquire", "announced a deal to buy"]
        )
        prose = f"{actor} {verb} {target} for {amount}."
        payload = {"target": target, "deal_value": amount}
        summary = f"{actor} agreed to acquire {target} for {amount}."
    elif event_type == "partnership":
        partner = facts["partner"]
        extra.append(partner)
        verb = rng.choice(
            ["announced a partnership with", "struck a deal with", "is teaming up with"]
        )
        prose = f"{actor} {verb} {partner} to deliver {cap}."
        payload = {"partner": partner, "capability": cap}
        summary = f"{actor} partnered with {partner} to deliver {cap}."
    elif event_type == "charter_approval":
        prose = (
            f"The {reg_name} approved {mid_actor}'s application to expand its "
            f"banking charter, clearing the way for new deposit products."
        )
        payload = {"regulator": reg_name, "charter_scope": "expanded deposit products"}
        summary = f"{reg_name} approved {mid_actor}'s expanded banking charter."
    elif event_type == "ai_announcement":
        ai_cap = facts["ai_capability"]
        verb = rng.choice(["unveiled", "introduced", "debuted"])
        prose = f"{actor} {verb} {prod}, {ai_cap}."
        payload = {"product": prod, "capability": ai_cap}
        summary = f"{actor} unveiled {prod}, an AI capability: {ai_cap}."
    elif event_type == "funding":
        lead = facts["lead_investor"]
        extra.append(lead)
        prose = f"{actor} raised {amount} in a round led by {lead}."
        payload = {"amount": amount, "lead_investor": lead}
        summary = f"{actor} raised {amount}, led by {lead}."
    elif event_type == "regulatory_action":
        prose = (
            f"The {reg_name} issued a consent order requiring {mid_actor} to "
            f"strengthen its compliance program and pay a {amount} penalty."
        )
        payload = {"regulator": reg_name, "penalty": amount}
        summary = f"{reg_name} ordered {mid_actor} to remediate compliance; {amount} penalty."
    elif event_type == "executive_change":
        exec_name = facts["exec_name"]
        exec_title = facts["exec_title"]
        prose = f"{actor} named {exec_name} as its new {exec_title}."
        payload = {"person": exec_name, "title": exec_title}
        summary = f"{actor} appointed {exec_name} as {exec_title}."
        extra.append(exec_name)
    elif event_type == "market_entry":
        city = facts["city"]
        prose = f"{actor} is entering the {city} market with a localized product suite."
        payload = {"market": city}
        summary = f"{actor} entered the {city} market."
    else:  # pragma: no cover - defensive
        raise ValueError(f"unknown event_type {event_type}")

    gt_event = {"event_type": event_type, "summary": summary, "payload": payload}
    return prose, gt_event, extra


# ---------------------------------------------------------------------------
# Title generation — distinct, event-evocative, never generically numbered.
# ---------------------------------------------------------------------------


def _earnings_quarter_year(published_at: datetime) -> tuple[int, int]:
    """Derive (quarter, year) from a published_at datetime the same way
    render_earnings_call does, so both agree deterministically."""
    return (published_at.month - 1) // 3 + 1, published_at.year


def build_title(rng: random.Random, spec: DocSpec) -> str:
    """Title derived from the SAME pre-rolled facts the body uses, so the
    headline and the body always name the same product / target / amount."""
    actor = spec.competitor_name or "Industry"
    topic = spec.topics[0]
    if spec.is_filler:
        templates = [
            f"What {topic} Momentum Means for the Payments Stack",
            f"The State of {topic} Heading Into {spec.published_at.year}",
            f"{topic} Is Reshaping How Fintechs Compete",
            f"Five Forces Driving {topic} This Quarter",
        ]
        return rng.choice(templates)
    facts = spec.fixed_event or {}
    et = facts.get("event_type")
    prod = facts.get("product", product_name(rng))
    amount = facts.get("amount", dollar_amount(rng))
    topic = facts.get("headline_topic", topic)
    # earnings_call: always return the canonical "Company Qn YYYY Earnings Call"
    # title so the JSON title is byte-identical to the H1 rendered by
    # render_earnings_call.  The prod/amount draws above still happen (preserving
    # RNG state for subsequent docs), but the title is overridden here for EC docs.
    if spec.doc_type == "earnings_call":
        quarter, year = _earnings_quarter_year(spec.published_at)
        return f"{actor} Q{quarter} {year} Earnings Call"
    if et == "product_launch":
        verbs = ["Unveils", "Launches", "Debuts", "Rolls Out", "Ships"]
        kind = rng.choice(["Suite", "Platform", "Toolkit"])
        return f"{actor} {rng.choice(verbs)} {prod}, {article_for(topic)} {topic} {kind}"
    if et == "acquisition":
        return f"{actor} to Acquire {facts['target']} in {amount} Deal"
    if et == "partnership":
        return f"{actor} Partners With {facts['partner']} to Expand {topic}"
    if et == "charter_approval":
        return f"Regulators Approve {actor}'s Expanded Banking Charter"
    if et == "ai_announcement":
        return f"{actor} Introduces {prod}, an AI-Powered {topic} Engine"
    if et == "funding":
        return f"{actor} Raises {amount} to Accelerate {topic}"
    if et == "regulatory_action":
        return f"{actor} Faces {amount} Order Over {topic} Controls"
    if et == "executive_change":
        return f"{actor} Names {facts['exec_name']} as {facts['exec_title']}"
    if et == "market_entry":
        return f"{actor} Expands {topic} Push Into New Markets"
    return f"{actor} Advances Its {topic} Strategy"


# ---------------------------------------------------------------------------
# Body renderers — one family per doc_type with chunker-relevant structure.
# ---------------------------------------------------------------------------


def topic_coverage_sentence(rng: random.Random, spec: DocSpec) -> str:
    """One sentence that names EVERY ground-truth topic, so the prose always
    mentions the topics the sidecar attributes (extractor has real signal)."""
    actor = spec.competitor_name or "The company"
    topics = spec.topics
    listed = topics[0] if len(topics) == 1 else ", ".join(topics[:-1]) + f" and {topics[-1]}"
    frames = [
        f"The initiative touches several of {actor}'s priorities, spanning {listed}.",
        f"Taken together, the news bears on {listed} for {actor}.",
        f"{actor} positioned the move at the intersection of {listed}.",
    ]
    return rng.choice(frames)


def paragraph(rng: random.Random, spec: DocSpec, event_prose: str | None) -> str:
    """A single body paragraph weaving ONE topic + a metric (+ optional event).

    Each paragraph picks a single topic and one of several sentence frames, so
    consecutive paragraphs in the same document read distinctly rather than
    repeating a fixed template."""
    actor = spec.competitor_name or "The firm"
    topic = rng.choice(spec.topics)
    phrase = topic_phrase(rng, topic)
    metric = metric_clause(rng)
    city = rng.choice(CITIES)
    partner = rng.choice(PARTNER_COMPANIES)

    topic_frames = [
        f"The move deepens {actor}'s investment in {topic}, building on {phrase}.",
        f"{actor} has been expanding its {topic} capabilities, most recently with {phrase}.",
        f"Central to the announcement is {phrase}, which {actor} frames as a {topic} bet.",
        f"Industry watchers see {topic} as a battleground, and {phrase} is {actor}'s answer.",
        f"On {topic}, {actor} is leaning into {phrase} to differentiate from rivals.",
        f"The {topic} push reflects customer demand for {phrase}.",
    ]
    metric_frames = [
        f"In the most recent period the company {metric}.",
        f"Management noted the company {metric} over the trailing quarter.",
        f"By the firm's own figures, it {metric} during the period.",
        f"Operationally, {actor} {metric}.",
    ]
    color_frames = [
        f"The company said it would prioritize rollout in {city} before expanding further.",
        f"Early adopters such as {partner} have begun piloting the capability.",
        "Analysts expect competitors to respond within the next two quarters.",
        f"The work builds on infrastructure {actor} has invested in over several years.",
    ]

    pieces: list[str] = []
    if event_prose:
        pieces.append(event_prose)
    pieces.append(rng.choice(topic_frames))
    # Mix in a metric and/or a color sentence for texture (not every time).
    if rng.random() < 0.7:
        pieces.append(rng.choice(metric_frames))
    if rng.random() < 0.5:
        pieces.append(rng.choice(color_frames))
    return " ".join(pieces)


def render_press_release(rng: random.Random, spec: DocSpec) -> str:
    actor = spec.competitor_name or "Industry Coalition"
    dl = dateline(rng, spec.published_at)
    event_prose = None
    if spec.fixed_event:
        event_prose, gt, extra = build_event(rng, spec.fixed_event, spec.competitor_name)
        spec.events.append(gt)
        spec.competitors_mentioned.extend(extra)
    quote_name = full_name(rng)
    quote_title = rng.choice(EXEC_TITLES)
    n_paras = rng.randint(3, 6)
    lines: list[str] = []
    lines.append(f"# {spec.title}")
    lines.append("")
    body_first = paragraph(rng, spec, event_prose)
    lines.append(f"*{dl}* — {body_first} {topic_coverage_sentence(rng, spec)}")
    lines.append("")
    lines.append(
        f'"{rng.choice(["This is a defining moment for our customers.", "We built this for the long term.", "Our partners asked for this, and we delivered."])} '
        f'{topic_phrase(rng, spec.topics[0]).capitalize()} is now core to how we operate," '
        f"said {quote_name}, {quote_title} at {actor}."
    )
    lines.append("")
    for _ in range(max(0, n_paras - 2)):
        lines.append(paragraph(rng, spec, None))
        lines.append("")
    # Boilerplate "About" trailer (the chunker isolates this paragraph).
    lines.append(
        f"About {actor}\n\n{actor} is a financial-technology company focused on "
        f"{topic_phrase(rng, spec.topics[0])}. The company serves customers "
        f"across {rng.choice(CITIES)} and additional markets. This is synthetic "
        f"demonstration content."
    )
    lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_product_launch(rng: random.Random, spec: DocSpec) -> str:
    actor = spec.competitor_name or "Industry Coalition"
    dl = dateline(rng, spec.published_at)
    # product_launch docs always carry a product_launch event (fixed_event is
    # guaranteed a product_launch by the planner).
    event_prose, gt, extra = build_event(rng, spec.fixed_event, spec.competitor_name)
    spec.events.append(gt)
    spec.competitors_mentioned.extend(extra)
    prod = gt["payload"]["product"]
    quote_name = full_name(rng)
    quote_title = rng.choice(EXEC_TITLES)
    lines: list[str] = []
    lines.append(f"# {spec.title}")
    lines.append("")
    lines.append(
        f"*{dl}* — {event_prose} {paragraph(rng, spec, None)} "
        f"{topic_coverage_sentence(rng, spec)}"
    )
    lines.append("")
    lines.append("## Key features")
    lines.append("")
    feats = rng.sample(
        [
            f"{topic_phrase(rng, spec.topics[0]).capitalize()}",
            f"Real-time dashboards that {metric_clause(rng)}",
            f"Native integrations with {rng.choice(PARTNER_COMPANIES)}",
            "Role-based access controls and full audit logging",
            "A self-serve onboarding flow that activates in minutes",
            f"Built-in support for {topic_phrase(rng, spec.topics[-1])}",
        ],
        k=rng.randint(3, 5),
    )
    for f in feats:
        lines.append(f"- {f}")
    lines.append("")
    lines.append(
        f'"{prod} reflects everything our customers told us they needed," '
        f"said {quote_name}, {quote_title} at {actor}."
    )
    lines.append("")
    price = rng.choice(
        [
            f"{prod} is generally available today, with pricing starting at "
            f"${rng.randint(49, 499)} per month.",
            f"{prod} enters general availability across {rng.choice(CITIES)} and "
            f"other regions next quarter, with usage-based pricing.",
            f"{prod} is available now to existing customers at no additional cost; "
            f"broader availability follows in {DATELINE_MONTHS[(spec.published_at.month % 12)]}.",
        ]
    )
    lines.append("## Availability and pricing")
    lines.append("")
    lines.append(price)
    lines.append("")
    lines.append(
        f"About {actor}\n\n{actor} builds financial infrastructure. This is "
        f"synthetic demonstration content."
    )
    lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_news_article(rng: random.Random, spec: DocSpec) -> str:
    byline = full_name(rng)
    outlet = spec.source_name
    event_prose = None
    if spec.fixed_event:
        event_prose, gt, extra = build_event(rng, spec.fixed_event, spec.competitor_name)
        spec.events.append(gt)
        spec.competitors_mentioned.extend(extra)
    # News may reference a SECOND competitor for color.
    second = None
    if rng.random() < 0.45:
        pool = [c for c, _ in COMPETITORS if c != spec.competitor_name]
        second = rng.choice(pool)
        spec.competitors_mentioned.append(second)
    n_paras = rng.randint(4, 8)
    quote_name = full_name(rng)
    quote_role = rng.choice(["an analyst", "a payments strategist", "an industry observer"])
    quote_firm = rng.choice(ANALYST_FIRMS)
    lines: list[str] = []
    lines.append(f"# {spec.title}")
    lines.append("")
    lines.append(f"*By {byline} — {outlet}*")
    lines.append("")
    lead = event_prose or (
        f"{spec.competitor_name or 'The fintech sector'} is drawing fresh attention "
        f"for its work on {spec.topics[0]}."
    )
    lines.append(f"{lead} {topic_coverage_sentence(rng, spec)}")
    lines.append("")
    for i in range(n_paras):
        # Guard: only inject competitor comparison when BOTH are truthy to
        # prevent "None" appearing in prose when competitor_name is absent.
        if i == 1 and second and spec.competitor_name:
            lines.append(
                f"The development puts {spec.competitor_name} in closer competition "
                f"with {second}, which has pursued {topic_phrase(rng, spec.topics[-1])}."
            )
        else:
            lines.append(paragraph(rng, spec, None))
        lines.append("")
    lines.append(
        f'"{rng.choice(["This raises the stakes for the whole category.", "It is a logical next step, but execution will matter.", "Expect rivals to respond quickly."])}," '
        f"said {quote_name}, {quote_role} at {quote_firm}."
    )
    lines.append("")
    lines.append(
        f"{spec.competitor_name or 'The company'} did not immediately respond to a "
        f"request for comment. This is synthetic demonstration content."
    )
    lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_regulatory_announcement(rng: random.Random, spec: DocSpec) -> str:
    # source_name is a regulator; competitor_name is usually null (handled by
    # planner), but when present the rule still names the firm.
    reg_full = spec.source_name
    subject = spec.competitor_name
    rule_no = f"{spec.published_at.year}-{rng.randint(1, 99):03d}"
    event_prose = None
    if spec.fixed_event:
        event_prose, gt, extra = build_event(rng, spec.fixed_event, spec.competitor_name)
        spec.events.append(gt)
        spec.competitors_mentioned.extend(extra)
    lines: list[str] = []
    lines.append(f"# {spec.title}")
    lines.append("")
    lines.append(
        f"Issued by the {reg_full}. Docket No. {rule_no}. "
        f"Effective {DATELINE_MONTHS[spec.published_at.month - 1]} "
        f"{spec.published_at.day}, {spec.published_at.year}."
    )
    lines.append("")
    # Numbered top-level clauses the chunker splits on (## 1., ## 2., ...).
    clauses: list[tuple[str, str]] = []
    clauses.append(
        (
            "Purpose and Scope",
            f"This action sets forth the requirements applicable to covered "
            f"institutions with respect to {spec.topics[0]}. "
            + (event_prose or "")
            + f" The {reg_full} adopts these provisions under its supervisory authority.",
        )
    )
    clauses.append(
        (
            "Definitions",
            f"For purposes of this issuance, 'covered institution' means any entity "
            f"engaged in {topic_phrase(rng, spec.topics[0])}"
            + (f", including {subject}." if subject else " within the regulated perimeter."),
        )
    )
    clauses.append(
        (
            "Requirements",
            f"Each covered institution shall maintain controls reasonably designed to "
            f"address {spec.topics[-1]}, including {topic_phrase(rng, spec.topics[-1])}. "
            f"Institutions shall document these controls and make them available upon examination.",
        )
    )
    if len(spec.topics) >= 2:
        clauses.append(
            (
                "Reporting and Recordkeeping",
                f"Covered institutions shall file reports describing their {spec.topics[1]} "
                f"posture no less than annually and retain supporting records for five years.",
            )
        )
    clauses.append(
        (
            "Effective Date",
            f"This action takes effect ninety (90) days after publication. "
            f"Questions may be directed to the {reg_full}. "
            f"This is synthetic demonstration content.",
        )
    )
    for i, (heading, text) in enumerate(clauses, start=1):
        # "## 1. Heading" matches the regulatory clause detection rule.
        lines.append(f"## {i}. {heading}")
        lines.append("")
        # Nested numbered clauses (e.g. "3.1.") for deeper section_path
        # coverage. The trailing period makes them match the chunker's clause
        # regex ^\(?\d+(\.\d+)*\)?[.)]\s (plan §6.1.3).
        if heading == "Requirements":
            lines.append(f"{i}.1. {text}")
            lines.append("")
            lines.append(
                f"{i}.2. Where a deficiency is identified, the covered institution shall "
                f"remediate within a reasonable period and notify the {reg_full}."
            )
        else:
            lines.append(text)
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_earnings_call(rng: random.Random, spec: DocSpec) -> str:
    actor = spec.competitor_name  # always set for earnings calls (planner).
    # Quarter and year are derived via the shared helper (same as build_title).
    quarter, year = _earnings_quarter_year(spec.published_at)
    ceo = full_name(rng)
    cfo = full_name(rng)
    ir = full_name(rng)
    event_prose = None
    if spec.fixed_event:
        event_prose, gt, extra = build_event(rng, spec.fixed_event, spec.competitor_name)
        spec.events.append(gt)
        spec.competitors_mentioned.extend(extra)
    lines: list[str] = []
    # H1 uses spec.title which was set by build_title → byte-identical strings.
    lines.append(f"# {spec.title}")
    lines.append("")
    lines.append("## Prepared Remarks")
    lines.append("")
    # Speaker turns: "**Name — Title:** paragraph" (chunker splits on these).
    lines.append(
        f"**{ir} — Head of Investor Relations:** "
        f"Thank you for joining {actor}'s Q{quarter} {year} earnings call. "
        f"Before we begin, note that all figures are illustrative and this is "
        f"synthetic demonstration content."
    )
    lines.append("")
    ceo_remarks = f"We had a strong quarter. {event_prose or ''} ".strip()
    ceo_remarks += (
        f" Our {spec.topics[0]} strategy is paying off — we are leaning into "
        f"{topic_phrase(rng, spec.topics[0])}. We also {metric_clause(rng)}. "
        f"{topic_coverage_sentence(rng, spec)}"
    )
    lines.append(f"**{ceo} — Chief Executive Officer:** {ceo_remarks}")
    lines.append("")
    lines.append(
        f"**{cfo} — Chief Financial Officer:** "
        f"Turning to the numbers, we {metric_clause(rng)} and {metric_clause(rng)}. "
        f"We continue to invest in {spec.topics[-1]}, specifically "
        f"{topic_phrase(rng, spec.topics[-1])}."
    )
    lines.append("")
    lines.append("## Q&A")
    lines.append("")
    n_q = rng.randint(2, 3)
    for qi in range(1, n_q + 1):
        analyst = full_name(rng)
        firm = rng.choice(ANALYST_FIRMS)
        topic = spec.topics[qi % len(spec.topics)]
        # Optional competitor mention inside Q&A for cross-competitor color.
        comp_mention = ""
        if rng.random() < 0.4:
            rival = rng.choice([c for c, _ in COMPETITORS if c != actor])
            spec.competitors_mentioned.append(rival)
            comp_mention = f" How do you see the competitive dynamic with {rival}?"
        lines.append(
            f"**{analyst} — {firm}:** "
            f"Thanks for taking my question. Can you talk about your {topic} roadmap?"
            f"{comp_mention}"
        )
        lines.append("")
        responder, role = rng.choice(
            [(ceo, "Chief Executive Officer"), (cfo, "Chief Financial Officer")]
        )
        lines.append(
            f"**{responder} — {role}:** "
            f"Great question. On {topic}, we are focused on {topic_phrase(rng, topic)}, "
            f"and we expect that to {rng.choice(['expand margins', 'grow accounts', 'deepen engagement'])} "
            f"over the next several quarters."
        )
        lines.append("")
    lines.append(
        f"**{ir} — Head of Investor Relations:** "
        f"That concludes today's call. Thank you all for joining."
    )
    lines.append("")
    return "\n".join(lines).rstrip() + "\n"


RENDERERS = {
    "press_release": render_press_release,
    "product_launch": render_product_launch,
    "news_article": render_news_article,
    "regulatory_announcement": render_regulatory_announcement,
    "earnings_call": render_earnings_call,
}


# ---------------------------------------------------------------------------
# Source / URL assignment.
# ---------------------------------------------------------------------------


def assign_source(rng: random.Random, spec: DocSpec) -> None:
    """Set source_name, source_slug, and a synthetic .example URL."""
    dt = spec.published_at
    date_path = dt.strftime("%Y/%m/%d")
    title_slug = slugify(spec.title)
    if spec.doc_type == "regulatory_announcement":
        reg_full, reg_slug = rng.choice(REGULATORS)
        spec.source_name = reg_full
        spec.source_slug = reg_slug
        spec.url = f"https://{reg_slug}.gov.example/{date_path}/{title_slug}"
    elif spec.doc_type == "news_article":
        outlet, outlet_slug = rng.choice(NEWS_OUTLETS)
        spec.source_name = outlet
        spec.source_slug = outlet_slug
        spec.url = f"https://www.{outlet_slug}.example/{date_path}/{title_slug}"
    else:  # press_release, product_launch, earnings_call
        if spec.competitor_name:
            comp_slug = COMPETITOR_BY_NAME[spec.competitor_name]
            spec.source_name = f"{spec.competitor_name} Newsroom"
            spec.source_slug = comp_slug
            host = "investor" if spec.doc_type == "earnings_call" else "press"
            spec.url = f"https://{host}.{comp_slug}.example/{date_path}/{title_slug}"
        else:
            spec.source_name = "Industry Wire"
            spec.source_slug = "industry"
            spec.url = f"https://wire.industry.example/{date_path}/{title_slug}"


# ---------------------------------------------------------------------------
# Planner — builds the deterministic list of DocSpecs (counts EXACT for 150).
# ---------------------------------------------------------------------------


def _scaled_counts(count: int) -> dict[str, int]:
    """Per-doc_type counts. EXACT base mix at 150; proportional otherwise."""
    if count == 150:
        return dict(BASE_COUNTS)
    total = sum(BASE_COUNTS.values())
    counts = {k: (v * count) // total for k, v in BASE_COUNTS.items()}
    # Distribute the rounding remainder by largest fractional part.
    assigned = sum(counts.values())
    remainder = count - assigned
    fracs = sorted(
        BASE_COUNTS,
        key=lambda k: ((BASE_COUNTS[k] * count) / total) - counts[k],
        reverse=True,
    )
    for k in fracs[:remainder]:
        counts[k] += 1
    return counts


def _date_in(rng: random.Random, lo: datetime, hi: datetime) -> datetime:
    span = int((hi - lo).total_seconds())
    return lo + timedelta(seconds=rng.randint(0, max(1, span)))


def plan_specs(rng: random.Random, count: int) -> list[DocSpec]:
    """Deterministically allocate doc_types, competitors, topics, events,
    dates, planted spikes, near-duplicate clusters, and noise."""
    counts = _scaled_counts(count)

    # Pool of doc_types in a fixed order, then assigned to slots.
    type_pool: list[str] = []
    for dt in DOC_TYPES:
        type_pool.extend([dt] * counts[dt])
    # Deterministic shuffle so doc_types interleave through the timeline.
    rng.shuffle(type_pool)

    specs: list[DocSpec] = []
    # No-competitor budget: ~10% of total. Reserve for regulatory + filler.
    no_comp_budget = max(1, round(count * 0.10))

    # Number of docs to plant per spike (scaled with corpus size).
    per_spike = max(6, round(count * 0.08))

    idx = 0

    def take_type(preferred: list[str]) -> str:
        """Pop a doc_type from the pool, preferring those in `preferred`."""
        for p in preferred:
            if p in type_pool:
                type_pool.remove(p)
                return p
        return type_pool.pop()

    # ---- 1. Planted spike docs (consume from the pool first) -------------
    for spike in PLANTED_SPIKES:
        for _ in range(per_spike):
            idx += 1
            # Spikes favor the narrative doc_types, not earnings/regulatory.
            dtp = take_type(["news_article", "press_release", "product_launch"])
            comp = rng.choice([c for c, _ in COMPETITORS])
            t = list(spike["topics"])
            # occasionally add a third overlapping topic for realism
            if rng.random() < 0.4:
                extra_t = rng.choice([x for x in TOPICS if x not in t])
                t.append(extra_t)
            event = _spike_event(rng, spike["name"])
            specs.append(
                DocSpec(
                    index=idx,
                    doc_type=dtp,
                    competitor_name=comp,
                    published_at=_date_in(rng, spike["lo"], spike["hi"]),
                    topics=t,
                    event_type=event,
                    planted_spike=spike["name"],
                )
            )

    # ---- 2. Near-duplicate clusters (3 clusters) -------------------------
    for c in range(3):
        idx, members = _build_cluster(rng, c, idx, take_type)
        specs.extend(members)

    # ---- 3. Remaining docs ----------------------------------------------
    remaining = count - len(specs)
    # Decide how many event-free filler docs (only narrative types).
    filler_target = max(4, round(count * 0.05))
    fillers_made = 0
    no_comp_used = sum(1 for s in specs if s.competitor_name is None)

    for _ in range(remaining):
        idx += 1
        dtp = type_pool.pop()
        # earnings calls ALWAYS have a competitor; regulatory usually none.
        if dtp == "earnings_call":
            comp = rng.choice([c for c, _ in COMPETITORS])
        elif dtp == "regulatory_announcement":
            # ~70% of regulatory docs are industry-wide (no competitor).
            if rng.random() < 0.7 and no_comp_used < no_comp_budget:
                comp = None
                no_comp_used += 1
            else:
                comp = rng.choice([c for c, _ in COMPETITORS])
        else:
            # small chance of an industry/no-competitor narrative piece
            if rng.random() < 0.08 and no_comp_used < no_comp_budget:
                comp = None
                no_comp_used += 1
            else:
                comp = rng.choice([c for c, _ in COMPETITORS])

        topics = _pick_topics(rng)
        is_filler = False
        event: str | None
        # Event-free filler: only news/press, must have analytical topic spread.
        if (
            fillers_made < filler_target
            and dtp in ("news_article", "press_release")
            and rng.random() < 0.5
        ):
            is_filler = True
            fillers_made += 1
            event = None
        else:
            event = _pick_event(rng, dtp, comp)

        specs.append(
            DocSpec(
                index=idx,
                doc_type=dtp,
                competitor_name=comp,
                published_at=_date_in(rng, WINDOW_START, WINDOW_END),
                topics=topics,
                event_type=event,
                is_filler=is_filler,
            )
        )

    # Sanity: pool must be exhausted and counts exact.
    assert not type_pool, f"unassigned doc_types remain: {type_pool}"
    assert len(specs) == count, f"planned {len(specs)} != {count}"
    return specs


def _spike_event(rng: random.Random, spike_name: str) -> str | None:
    if spike_name.startswith("ai_fraud"):
        return rng.choice(["ai_announcement", "product_launch", "partnership"])
    return rng.choice(["product_launch", "partnership", "market_entry"])


def _pick_topics(rng: random.Random) -> list[str]:
    """1-3 topics with deliberate overlap potential."""
    n = rng.choices([1, 2, 3], weights=[3, 5, 2])[0]
    return rng.sample(TOPICS, n)


# Map a doc_type to plausible event types (regulatory leans regulatory_action /
# charter_approval; product_launch handled by its own renderer).
def _pick_event(rng: random.Random, doc_type: str, comp: str | None) -> str | None:
    if doc_type == "product_launch":
        return "product_launch"
    if doc_type == "regulatory_announcement":
        return rng.choice(["regulatory_action", "charter_approval"])
    if doc_type == "earnings_call":
        # earnings calls sometimes surface an event, sometimes just metrics.
        return rng.choice(
            [None, "executive_change", "partnership", "ai_announcement", "market_entry"]
        )
    # press_release / news_article: any non-regulatory event.
    pool = [
        "product_launch",
        "acquisition",
        "partnership",
        "ai_announcement",
        "funding",
        "executive_change",
        "market_entry",
    ]
    return rng.choice(pool)


def _build_cluster(
    rng: random.Random,
    cluster_idx: int,
    idx: int,
    take_type,
) -> tuple[int, list[DocSpec]]:
    """One near-duplicate cluster: the SAME event, reported by a press_release
    and a news_article (and sometimes a 2nd news outlet), worded differently."""
    cluster_id = f"cluster-{cluster_idx + 1:02d}"
    comp = rng.choice([c for c, _ in COMPETITORS])
    # Pick a memorable event type per cluster.
    event = ["acquisition", "partnership", "charter_approval"][cluster_idx % 3]
    topics = _pick_topics(rng)
    # ONE shared event-facts dict so every member names the same target/amount;
    # only the connective wording differs between members (dedup/RRF test).
    shared_facts = roll_event_facts(rng, event, topics)
    when = _date_in(rng, WINDOW_START, WINDOW_END)
    # Members report within a few days of each other (syndication window).
    members: list[DocSpec] = []
    layout = [("press_release", 0), ("news_article", 1)]
    if rng.random() < 0.6:
        layout.append(("news_article", 2))  # second outlet
    for dt_pref, day_offset in layout:
        idx += 1
        chosen = take_type([dt_pref])
        # Clamp so no cluster member's published_at exceeds WINDOW_END.
        member_dt = min(
            when + timedelta(days=day_offset, hours=rng.randint(0, 12)),
            WINDOW_END,
        )
        members.append(
            DocSpec(
                index=idx,
                doc_type=chosen,
                competitor_name=comp,
                published_at=member_dt,
                topics=list(topics),
                event_type=event,
                cluster_id=cluster_id,
                fixed_event=dict(shared_facts),
            )
        )
    return idx, members


# ---------------------------------------------------------------------------
# Rendering + serialization.
# ---------------------------------------------------------------------------


def render_spec(rng: random.Random, spec: DocSpec) -> dict:
    """Render a DocSpec into the spine-schema dict (and fill ground truth)."""
    # Roll the event facts ONCE (unless the planner pre-seeded them, e.g. for a
    # shared near-duplicate cluster event). product_launch docs always carry a
    # product_launch event regardless of the planner's event_type.
    if spec.fixed_event is None and spec.event_type is not None:
        et = "product_launch" if spec.doc_type == "product_launch" else spec.event_type
        spec.fixed_event = roll_event_facts(rng, et, spec.topics)
    elif spec.doc_type == "product_launch" and (
        spec.fixed_event is None or spec.fixed_event.get("event_type") != "product_launch"
    ):
        spec.fixed_event = roll_event_facts(rng, "product_launch", spec.topics)

    # Title is derived from the SAME facts the body will use.
    spec.title = build_title(rng, spec)

    assign_source(rng, spec)
    spec.body_markdown = RENDERERS[spec.doc_type](rng, spec)

    # The actor is always "mentioned" when present.
    if spec.competitor_name:
        spec.competitors_mentioned.insert(0, spec.competitor_name)
    # De-dup mentions, keep only canonical competitor names, stable order.
    seen: set[str] = set()
    mentions: list[str] = []
    for m in spec.competitors_mentioned:
        if m in COMPETITOR_BY_NAME and m not in seen:
            seen.add(m)
            mentions.append(m)
    spec.competitors_mentioned = mentions

    doc_id = f"doc-mock-{spec.index:04d}"
    record: dict = {
        "id": doc_id,
        "doc_type": spec.doc_type,
        "source_name": spec.source_name,
        "title": spec.title,
        "url": spec.url,
        "published_at": iso_z(spec.published_at),
    }
    # Omit competitor_name entirely when there is none (per spec: omit or null).
    if spec.competitor_name is not None:
        record["competitor_name"] = spec.competitor_name
    record["body_markdown"] = spec.body_markdown
    record["is_synthetic"] = True
    return record


def filename_for(spec: DocSpec) -> str:
    date = spec.published_at.astimezone(UTC).strftime("%Y-%m-%d")
    who = COMPETITOR_BY_NAME.get(spec.competitor_name or "", spec.source_slug)
    title_slug = slugify(spec.title)
    return f"{date}_{spec.doc_type}_{who}_{title_slug}.json"


def serialize(record: dict) -> bytes:
    """Stable JSON bytes — insertion order is load-bearing for sha256 stability;
    do NOT sort keys (that would reorder the schema). 2-space indent, trailing
    newline, UTF-8, ensure_ascii=False."""
    text = json.dumps(record, indent=2, ensure_ascii=False)
    return (text + "\n").encode("utf-8")


# ---------------------------------------------------------------------------
# Main.
# ---------------------------------------------------------------------------


def generate(count: int, seed: int, out_dir: Path) -> dict:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Prune stale generated artifacts (deterministic, reproducible output).
    for stale in out_dir.glob("*.json"):
        stale.unlink()

    specs = plan_specs(rng, count)
    # Render in generation (index) order so ids are byte-stable.
    specs.sort(key=lambda s: s.index)

    counts_by_doc_type: Counter[str] = Counter()
    counts_by_competitor: Counter[str] = Counter()
    files_meta: list[dict] = []
    ground_truth: dict[str, dict] = {}
    cluster_index: dict[str, list[str]] = {}
    seen_names: set[str] = set()

    for spec in specs:
        record = render_spec(rng, spec)
        fname = filename_for(spec)
        # Guard against accidental filename collisions (disambiguate by id).
        if fname in seen_names:
            stem, ext = fname.rsplit(".", 1)
            fname = f"{stem}-{spec.index:04d}.{ext}"
        seen_names.add(fname)

        data = serialize(record)
        (out_dir / fname).write_bytes(data)

        counts_by_doc_type[spec.doc_type] += 1
        counts_by_competitor[spec.competitor_name or "(none)"] += 1
        files_meta.append({"filename": fname, "sha256": hashlib.sha256(data).hexdigest()})
        ground_truth[record["id"]] = {
            "doc_type": spec.doc_type,
            "published_at": iso_z(spec.published_at),
            "competitor_name": spec.competitor_name,
            "topics": spec.topics,
            "events": spec.events,
            "competitors_mentioned": spec.competitors_mentioned,
            "is_filler": spec.is_filler,
            "planted_spike": spec.planted_spike,
            "cluster_id": spec.cluster_id,
        }
        if spec.cluster_id:
            cluster_index.setdefault(spec.cluster_id, []).append(record["id"])

    files_meta.sort(key=lambda m: m["filename"])

    # Planted-trend metadata for the trend_agent eval (P4) to assert against.
    planted_trends = _planted_trend_meta(specs)

    near_dup_clusters = [
        {
            "cluster_id": cid,
            "doc_ids": sorted(ids),
            "note": "Same underlying event reported by multiple outlets (dedup/RRF test).",
        }
        for cid, ids in sorted(cluster_index.items())
    ]

    manifest = {
        "generated_with": {"seed": seed, "count": count},
        "schema": [
            "id",
            "doc_type",
            "source_name",
            "title",
            "url",
            "published_at",
            "competitor_name?",
            "body_markdown",
            "is_synthetic",
        ],
        "window": {"start": iso_z(WINDOW_START), "end": iso_z(WINDOW_END)},
        "counts_by_doc_type": {k: counts_by_doc_type[k] for k in DOC_TYPES},
        "counts_by_competitor": dict(sorted(counts_by_competitor.items())),
        "planted_trends": planted_trends,
        "near_duplicate_clusters": near_dup_clusters,
        "ground_truth_file": "GROUND_TRUTH.json",
        "files": files_meta,
    }
    manifest_bytes = serialize(manifest)
    (out_dir / "manifest.json").write_bytes(manifest_bytes)

    gt_doc = {
        "_about": (
            "Known-answer sidecar for the synthetic corpus. Keyed by document id. "
            "Consumed by later eval tasks (P3 golden questions, P4 labeled_docs). "
            "The MockSourceConnector does NOT read this file — only the doc JSONs."
        ),
        "generated_with": {"seed": seed, "count": count},
        "documents": ground_truth,
    }
    (out_dir / "GROUND_TRUTH.json").write_bytes(serialize(gt_doc))

    return manifest


def _planted_trend_meta(specs: list[DocSpec]) -> list[dict]:
    by_spike: dict[str, list[DocSpec]] = {}
    for s in specs:
        if s.planted_spike:
            by_spike.setdefault(s.planted_spike, []).append(s)
    meta: list[dict] = []
    descriptions = {
        "ai_fraud_feb_mar_2026": (
            "Deliberate surge of AI + Fraud Detection coverage in Feb-Mar 2026, "
            "above baseline — the trend_agent z-score must flag it."
        ),
        "embedded_baas_apr_may_2026": (
            "Deliberate cluster of Embedded Finance + BaaS coverage in Apr-May 2026, "
            "above baseline — the trend_agent z-score must flag it."
        ),
    }
    # Build a lookup of planned bounds from the module-level spike definitions.
    spike_bounds: dict[str, dict] = {sp["name"]: sp for sp in PLANTED_SPIKES}
    for name, group in sorted(by_spike.items()):
        dates = sorted(s.published_at for s in group)
        bounds = spike_bounds.get(name, {})
        meta.append(
            {
                "name": name,
                "topics": bounds.get("topics", []),
                "doc_count": len(group),
                "planned_lo": iso_z(bounds["lo"]) if "lo" in bounds else None,
                "planned_hi": iso_z(bounds["hi"]) if "hi" in bounds else None,
                "window_start": iso_z(dates[0]),
                "window_end": iso_z(dates[-1]),
                "doc_ids": sorted(f"doc-mock-{s.index:04d}" for s in group),
                "description": descriptions.get(name, ""),
            }
        )
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Pathword synthetic mock corpus.")
    parser.add_argument("--count", type=int, default=150, help="number of documents")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed (determinism)")
    parser.add_argument(
        "--out",
        type=str,
        default="data/mock",
        help="output directory (default: data/mock)",
    )
    args = parser.parse_args()

    out_dir = Path(args.out)
    manifest = generate(args.count, args.seed, out_dir)

    c = manifest["counts_by_doc_type"]
    summary = ", ".join(f"{k}={c[k]}" for k in DOC_TYPES)
    total = sum(c.values())
    print(f"Wrote {total} documents ({summary}) + manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
