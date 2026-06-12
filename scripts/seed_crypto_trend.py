"""Add a genuine recent CRYPTO velocity burst to the mock corpus (#36 trends).

The 150-doc corpus has high but *uniform* topic velocity (and its "planted spikes"
are too diffuse — 12 docs over 2 months on already-busy topics), so the §4.5
z-score trend agent (7-day window, z>=2) legitimately finds no trends at ANY
window. To give the demo a REAL trend, this writes 8 distinct, coherent synthetic
documents about a stablecoin/crypto-custody surge, dated in a tight 6-day window
just before "now", on the otherwise-quiet **Crypto** topic (~0.85 docs/week
baseline). Ingested, the ingestion classifier tags them Crypto, and the normal
7-day cron (run_at=now) then detects a genuine z>=2 Crypto spike — no spec change,
no fabricated rows, every value computed by the real agent over real (synthetic)
documents.

Run from the repo root, then ingest the new docs (an incremental run with an
explicit ``since`` before the burst window, so the connector's watermark does not
skip them):
    python scripts/seed_crypto_trend.py
    # then: POST /admin/ingestion/runs {"connector":"mock","since":"2026-06-05T00:00:00Z"}
"""  # noqa: E501

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

_MOCK_DIR = Path(__file__).resolve().parents[1] / "data" / "mock"

# (competitor, source, product, angle) — 8 distinct crypto-custody/stablecoin stories.
_STORIES: list[tuple[str, str, str, str]] = [
    (
        "Marqeta",
        "Ledger & Loom",
        "VaultChain Custody",
        "regulated digital-asset custody with on-chain settlement and stablecoin rails",
    ),
    (
        "Stripe",
        "The Settlement",
        "StableFlow Payouts",
        "USDC and USDT stablecoin payouts settling on public blockchains in seconds",
    ),
    (
        "Adyen",
        "Rail & Register",
        "ChainSettle",
        "tokenized-deposit settlement bridging fiat and on-chain crypto liquidity",
    ),
    (
        "Block",
        "Fintech Dispatch",
        "Cohort Custody",
        "self-custody wallet infrastructure and Bitcoin treasury settlement tooling",
    ),
    (
        "SoFi",
        "Ledger & Loom",
        "AssetVault",
        "retail crypto custody with staking and stablecoin yield accounts",
    ),
    (
        "Plaid",
        "The Settlement",
        "ChainLink Connect",
        "open-banking data rails extended to on-chain wallets and stablecoin balances",
    ),
    (
        "Green Dot",
        "Rail & Register",
        "TokenRail",
        "stablecoin-backed prepaid settlement and digital-asset custody for partners",
    ),
    (
        "Stripe",
        "Fintech Dispatch",
        "Onramp Reserve",
        "fiat-to-crypto onramp with regulated stablecoin reserves and proof-of-reserves",
    ),
]

# Tight 6-day window just before "now" (2026-06-12) so the trailing-7-day cron sees it.
_BASE = datetime(2026, 6, 6, 9, 0, 0, tzinfo=UTC)


def _slug(text: str) -> str:
    return "".join(c if c.isalnum() else "-" for c in text.lower()).strip("-")


def _body(comp: str, product: str, angle: str, source: str) -> str:
    return (
        f"# {comp} Unveils {product}\n\n"
        f"*By the {source} desk*\n\n"
        f"{comp} today announced {product}, {angle}. The launch lands amid a wave of "
        f"crypto-custody and stablecoin activity across the payments sector, with several "
        f"providers racing to offer regulated digital-asset settlement.\n\n"
        f"{product} supports stablecoin transfers (USDC, USDT), on-chain settlement, and "
        f"institutional-grade custody of crypto and tokenized assets. {comp} framed the move "
        f"as a response to surging demand for blockchain-based settlement rails and digital "
        f"asset treasury management among its banking and fintech customers.\n\n"
        f"Analysts noted the announcement is the latest in a concentrated burst of "
        f"crypto-custody and stablecoin product launches this week across the competitive set."
    )


def main() -> int:
    written = 0
    for i, (comp, source, product, angle) in enumerate(_STORIES):
        published = _BASE + timedelta(days=i * 6 // len(_STORIES), hours=i * 3)
        title = f"{comp} Unveils {product}, a Crypto-Custody and Stablecoin Suite"
        body = _body(comp, product, angle, source)
        # 4-digit id (the connector enforces ^doc-mock-\d{4}$); 9001+ stays clear
        # of the generator's 0001..0150 range.
        doc_id = f"doc-mock-{9001 + i}"
        slug = _slug(f"{comp}-{product}")
        doc = {
            "id": doc_id,
            "doc_type": "product_launch",
            "source_name": source,
            "title": title,
            "url": f"https://www.{_slug(source)}.example/2026/06/{6 + i}/{slug}",
            "published_at": published.isoformat().replace("+00:00", "Z"),
            "competitor_name": comp,
            "body_markdown": body,
            "is_synthetic": True,
        }
        fname = f"{published.date().isoformat()}_product_launch_{_slug(comp)}_{slug}.json"
        (_MOCK_DIR / fname).write_text(json.dumps(doc, indent=2), encoding="utf-8")
        written += 1
    print(f"wrote {written} crypto-surge docs to {_MOCK_DIR} (dated {_BASE.date()} .. +6d)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
