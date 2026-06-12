#!/usr/bin/env python3
"""Lightweight load smoke for the Pathword API (§12.4 / Phase 6 Task 7).

Logs in once, then fires a burst of concurrent GETs at the read surfaces and
reports p50/p95/max latency + error rate per endpoint. Exits non-zero if ANY
request errors or if p95 exceeds the budget — a fast, dependency-free
("``python scripts/load_smoke.py``") pre-demo confidence check, not a benchmark.

Usage:
    python scripts/load_smoke.py [--base-url URL] [--email E] [--password P]
                                 [--requests N] [--concurrency C] [--p95-ms MS]
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

_READ_ENDPOINTS = [
    "/documents?limit=25",
    "/competitors",
    "/events?limit=25",
    "/trends",
    "/alerts?limit=25",
    "/briefings?limit=25",
    "/users/me",
]


def _login(base_url: str, email: str, password: str) -> str:
    body = json.dumps({"email": email, "password": password}).encode()
    req = urllib.request.Request(
        f"{base_url}/auth/login",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:  # noqa: S310 — localhost only.
        return str(json.loads(resp.read())["accessToken"])


def _timed_get(base_url: str, path: str, token: str) -> tuple[int, float]:
    """Return (status_code, latency_ms). status 0 marks a transport error."""
    req = urllib.request.Request(
        f"{base_url}{path}", headers={"Authorization": f"Bearer {token}"}
    )
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:  # noqa: S310 — localhost only.
            resp.read()
            status = resp.status
    except urllib.error.HTTPError as exc:
        status = exc.code
    except Exception:  # noqa: BLE001 — connection refused / timeout → transport error.
        status = 0
    return status, (time.perf_counter() - start) * 1000.0


def _pct(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = max(0, min(len(ordered) - 1, round(pct / 100 * (len(ordered) - 1))))
    return ordered[k]


def main() -> int:
    parser = argparse.ArgumentParser(description="Pathword API load smoke.")
    parser.add_argument("--base-url", default="http://localhost:8000/api/v1")
    parser.add_argument("--email", default="analyst@pathword.local")
    parser.add_argument("--password", default="Pathword!Demo1")
    parser.add_argument("--requests", type=int, default=40, help="requests per endpoint")
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--p95-ms", type=float, default=2000.0, help="p95 latency budget (ms)")
    args = parser.parse_args()

    try:
        token = _login(args.base_url, args.email, args.password)
    except Exception as exc:  # noqa: BLE001
        print(f"FAIL: login to {args.base_url} failed: {exc}", file=sys.stderr)
        return 1

    print(
        f"Load smoke: {args.requests} req/endpoint × {len(_READ_ENDPOINTS)} endpoints, "
        f"concurrency {args.concurrency}, p95 budget {args.p95_ms:.0f} ms\n"
    )
    print(f"{'endpoint':<28} {'n':>4} {'errors':>7} {'p50':>8} {'p95':>8} {'max':>8}")
    print("-" * 70)

    total_errors = 0
    worst_p95 = 0.0
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        for path in _READ_ENDPOINTS:
            # Map over a list of the SAME path so each call gets the path as its arg
            # (a default-arg lambda would be overridden by map's positional item).
            results = list(
                pool.map(lambda p: _timed_get(args.base_url, p, token), [path] * args.requests)
            )
            latencies = [ms for _, ms in results]
            errors = sum(1 for status, _ in results if status == 0 or status >= 400)
            p50, p95, mx = _pct(latencies, 50), _pct(latencies, 95), max(latencies, default=0.0)
            total_errors += errors
            worst_p95 = max(worst_p95, p95)
            print(
                f"{path:<28} {len(results):>4} {errors:>7} "
                f"{p50:>7.0f}m {p95:>7.0f}m {mx:>7.0f}m"
            )

    print("-" * 70)
    ok = total_errors == 0 and worst_p95 <= args.p95_ms
    verdict = "PASS" if ok else "FAIL"
    print(f"\n{verdict}: {total_errors} error(s), worst p95 {worst_p95:.0f} ms")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
