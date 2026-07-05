"""Smoke tests for the secrets-manager abstraction."""
from __future__ import annotations

import os

import pytest

from core import secrets


pytestmark = pytest.mark.unit


def test_env_backend_reads_from_environ(monkeypatch):
    monkeypatch.setenv("MY_TEST_SECRET", "abc123")
    secrets.reset_backend_for_testing()
    assert secrets.get("MY_TEST_SECRET") == "abc123"


def test_env_backend_returns_default_when_missing(monkeypatch):
    monkeypatch.delenv("MISSING_SECRET_TEST", raising=False)
    secrets.reset_backend_for_testing()
    assert secrets.get("MISSING_SECRET_TEST", default="fallback") == "fallback"


def test_require_raises_when_missing(monkeypatch):
    monkeypatch.delenv("STRICT_REQUIRE_TEST", raising=False)
    secrets.reset_backend_for_testing()
    with pytest.raises(RuntimeError, match="STRICT_REQUIRE_TEST"):
        secrets.require("STRICT_REQUIRE_TEST")


def test_require_returns_value(monkeypatch):
    monkeypatch.setenv("REQUIRED_SECRET", "ok")
    secrets.reset_backend_for_testing()
    assert secrets.require("REQUIRED_SECRET") == "ok"


def test_refresh_clears_cache(monkeypatch):
    monkeypatch.setenv("RTSEC", "before")
    secrets.reset_backend_for_testing()
    assert secrets.get("RTSEC") == "before"
    monkeypatch.setenv("RTSEC", "after")
    # Without refresh the cached value sticks (this is the documented contract).
    assert secrets.get("RTSEC") == "before"
    secrets.refresh()
    assert secrets.get("RTSEC") == "after"


def test_unknown_backend_falls_back_to_env(monkeypatch):
    monkeypatch.setenv("SECRETS_BACKEND", "definitely-not-a-real-backend")
    monkeypatch.setenv("FALLBACK_KEY", "v")
    secrets.reset_backend_for_testing()
    assert secrets.get("FALLBACK_KEY") == "v"
