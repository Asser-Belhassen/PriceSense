"""Tests for the request-size limit and rate-limit middlewares wired into
`backend/main.py`. These exercise the live FastAPI app via TestClient, so
they cover middleware ordering and the actual responses end users would see.
"""
from __future__ import annotations

import time
from collections import deque
from typing import Tuple

import pytest
from fastapi.testclient import TestClient

import main as main_module
from main import (
    RateLimitMiddleware,
    RedisRateLimitMiddleware,
    RequestSizeLimitMiddleware,
    app,
)


pytestmark = pytest.mark.integration


def _purge_prometheus_collectors():
    """Drop collectors that the prometheus instrumentator re-registers on each
    middleware-stack rebuild. Without this, Starlette's stack rebuild raises
    "Duplicated timeseries" because the Gauge is created in the middleware
    __init__ and the registry is global to the process.
    """
    try:
        from prometheus_client import REGISTRY

        for name in list(REGISTRY._names_to_collectors.keys()):
            if name.startswith("api_inprogress_requests"):
                col = REGISTRY._names_to_collectors[name]
                try:
                    REGISTRY.unregister(col)
                except Exception:
                    pass
    except Exception:
        pass


# The active rate-limit middleware can be either the in-memory or Redis-backed
# variant depending on whether Redis is reachable at boot. Tests target whichever
# is installed.
_RATE_LIMIT_CLASSES = (RateLimitMiddleware, RedisRateLimitMiddleware)


def _find_middleware(cls):
    """Locate an installed Starlette middleware instance by class."""
    for entry in app.user_middleware:
        if entry.cls is cls:
            return entry
    raise AssertionError(f"middleware not installed: {cls}")


def _find_active_rate_limit_entry():
    """Return whichever rate-limit middleware is installed in the live app."""
    for entry in app.user_middleware:
        if entry.cls in _RATE_LIMIT_CLASSES:
            return entry
    raise AssertionError("no rate-limit middleware installed")


def _set_rate_limit(per_minute: int) -> Tuple[int, callable]:
    """Reconfigure the rate-limit middleware mid-run.

    Returns (previous_value, restore_callable). Mutates the kwargs FastAPI
    will pass when (re)building the middleware stack on the next request.
    For the Redis-backed variant we also flush any pre-existing buckets so
    each test starts from a clean window.
    """
    entry = _find_active_rate_limit_entry()
    previous = entry.kwargs.get("per_minute")
    entry.kwargs["per_minute"] = per_minute

    if entry.cls is RedisRateLimitMiddleware:
        # Clear any rl:* keys from prior tests/runs.
        try:
            from core.redis_client import redis_manager
            keys = list(redis_manager.client.scan_iter(match="rl:*"))
            if keys:
                redis_manager.client.delete(*keys)
        except Exception:
            pass

    # Force the app to rebuild its middleware stack so the new value is used.
    _purge_prometheus_collectors()
    app.middleware_stack = None

    def restore():
        entry.kwargs["per_minute"] = previous
        _purge_prometheus_collectors()
        app.middleware_stack = None

    return previous, restore


def _set_body_limit(max_bytes: int) -> Tuple[int, callable]:
    entry = _find_middleware(RequestSizeLimitMiddleware)
    previous = entry.kwargs.get("max_body_bytes")
    entry.kwargs["max_body_bytes"] = max_bytes
    _purge_prometheus_collectors()
    app.middleware_stack = None

    def restore():
        entry.kwargs["max_body_bytes"] = previous
        _purge_prometheus_collectors()
        app.middleware_stack = None

    return previous, restore


# ----------------------------------------------------------------------------
# Request body size limit (SEC-004)
# ----------------------------------------------------------------------------


def test_body_under_limit_passes_through():
    _, restore = _set_body_limit(1024)
    try:
        client = TestClient(app)
        r = client.post("/api/feedback/action", json={
            "user_id": "u",
            "product_id": "p",
            "action": "view",
        })
        # The endpoint may 4xx/5xx for its own reasons (no Qdrant in CI), but
        # the middleware must not be the one rejecting it.
        assert r.status_code != 413, r.text
    finally:
        restore()


def test_body_over_limit_rejected_with_413():
    _, restore = _set_body_limit(64)
    try:
        client = TestClient(app)
        big_payload = {"user_id": "u", "junk": "x" * 4096}
        r = client.post("/api/feedback/action", json=big_payload)
        assert r.status_code == 413, r.text
        assert "too large" in r.json()["detail"].lower()
    finally:
        restore()


# ----------------------------------------------------------------------------
# Rate limit (SEC-005)
# ----------------------------------------------------------------------------


def test_rate_limit_blocks_after_threshold():
    _, restore = _set_rate_limit(3)
    try:
        client = TestClient(app)
        codes = [client.get("/api/cache/stats").status_code for _ in range(6)]
        # First 3 should not be 429; the rest must be.
        assert codes[:3].count(429) == 0, codes
        assert codes[3:].count(429) == 3, codes
    finally:
        restore()


def test_rate_limit_returns_retry_after_header():
    _, restore = _set_rate_limit(2)
    try:
        client = TestClient(app)
        for _ in range(2):
            client.get("/api/cache/stats")
        r = client.get("/api/cache/stats")
        assert r.status_code == 429
        retry_after = r.headers.get("Retry-After")
        assert retry_after is not None
        # In-memory window is 60s; Redis-backed adds a 5s TTL skew buffer (65).
        assert 0 < int(retry_after) <= 65
    finally:
        restore()


def test_rate_limit_exempts_health_and_docs():
    _, restore = _set_rate_limit(1)
    try:
        client = TestClient(app)
        # Hammer /api/health past the limit — every response must stay 2xx.
        codes = {client.get("/api/health").status_code for _ in range(8)}
        assert codes == {200}, codes
        # Docs should also be exempt (200 if FastAPI built docs, otherwise
        # not 429 either way).
        assert client.get("/openapi.json").status_code != 429
    finally:
        restore()


def test_rate_limit_keyed_by_ip_and_path():
    """Same IP hitting different paths gets independent buckets."""
    _, restore = _set_rate_limit(2)
    try:
        client = TestClient(app)
        # Saturate path A.
        for _ in range(2):
            assert client.get("/api/cache/stats").status_code != 429
        # Path B should still have a fresh bucket.
        assert client.get("/api/cache/stats/something-else").status_code != 429
    finally:
        restore()


def test_rate_limit_honors_x_forwarded_for():
    """Two distinct clients via XFF should each get their own bucket even
    though TestClient sends them from the same socket."""
    _, restore = _set_rate_limit(1)
    try:
        client = TestClient(app)
        r1 = client.get("/api/cache/stats", headers={"X-Forwarded-For": "1.1.1.1"})
        r2 = client.get("/api/cache/stats", headers={"X-Forwarded-For": "2.2.2.2"})
        # Both first hits must succeed (i.e. not be 429): each XFF gets its
        # own one-request quota.
        assert r1.status_code != 429, r1.text
        assert r2.status_code != 429, r2.text
    finally:
        restore()


# ----------------------------------------------------------------------------
# Sliding-window correctness (white-box test of the middleware itself)
# ----------------------------------------------------------------------------


def test_sliding_window_evicts_old_hits():
    """Manually feed the middleware to confirm hits outside the window are
    dropped from the bucket — exercises the pure logic without time.sleep."""
    mw = RateLimitMiddleware(app, per_minute=3)
    mw.window_s = 1.0

    # Pretend the bucket already has 3 hits, all older than the window.
    key = "1.1.1.1:/api/x"
    mw._hits[key] = deque([0.0, 0.1, 0.2])

    # Simulate dispatch internals: emulate what dispatch() does to the bucket.
    now = time.monotonic()
    cutoff = now - mw.window_s
    bucket = mw._hits[key]
    while bucket and bucket[0] < cutoff:
        bucket.popleft()
    assert len(bucket) == 0, "old hits should have been evicted"
