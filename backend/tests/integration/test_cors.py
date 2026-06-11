"""CORS middleware tests (§8.6 — the browser SPA calls the API cross-origin).

Without these headers the frontend's direct browser→API calls are blocked by the
browser's same-origin policy, so login (and every authed request) fails silently.
"""

from __future__ import annotations

import httpx
import pytest

pytestmark = pytest.mark.integration


async def test_cors_preflight_allows_frontend_origin(app_client: httpx.AsyncClient) -> None:
    """An OPTIONS preflight from an allowed origin echoes Access-Control-Allow-Origin."""
    resp = await app_client.options(
        "/api/v1/auth/login",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type,authorization",
        },
    )
    assert resp.status_code == 200
    assert resp.headers.get("access-control-allow-origin") == "http://localhost:3000"


async def test_cors_header_on_actual_request(app_client: httpx.AsyncClient) -> None:
    """The allow-origin header rides actual responses too (even the 401 path)."""
    resp = await app_client.get(
        "/api/v1/users/me",
        headers={"Origin": "http://localhost:3100"},
    )
    assert resp.status_code == 401  # no bearer token
    assert resp.headers.get("access-control-allow-origin") == "http://localhost:3100"
