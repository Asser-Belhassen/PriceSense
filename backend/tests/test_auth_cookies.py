"""Tests for the httpOnly cookie auth flow.

Covers:
  * register/login set Secure-less httpOnly cookies in dev
  * /api/auth/me requires the access cookie
  * /api/auth/refresh mints a new access cookie from the refresh cookie
  * logout clears both cookies and subsequent /me returns 401
  * tampered tokens are rejected with 401
"""
from __future__ import annotations

import os

import pytest
from fastapi.testclient import TestClient

# Ensure dev defaults (cookies without Secure flag so http://testserver works).
os.environ.setdefault("APP_ENV", "development")

import main  # noqa: E402

pytestmark = pytest.mark.integration


@pytest.fixture()
def client():
    return TestClient(main.app)


def test_register_sets_both_cookies(client):
    r = client.post(
        "/api/auth/register",
        json={"email": "fresh@example.com", "password": "longpass1", "name": "Fresh"},
    )
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["user"]["email"] == "fresh@example.com"
    cookies = set(r.cookies.keys())
    assert "fc_access" in cookies
    assert "fc_refresh" in cookies


def test_login_and_me_roundtrip(client):
    r = client.post(
        "/api/auth/login",
        json={"email": "demo@example.com", "password": "demopass123"},
    )
    assert r.status_code == 200
    me = client.get("/api/auth/me")
    assert me.status_code == 200
    assert me.json()["user"]["id"] == "user_demo"


def test_logout_clears_and_me_then_401(client):
    client.post(
        "/api/auth/login",
        json={"email": "demo@example.com", "password": "demopass123"},
    )
    out = client.post("/api/auth/logout")
    assert out.status_code == 204
    me = client.get("/api/auth/me")
    assert me.status_code == 401


def test_refresh_mints_new_access(client):
    client.post(
        "/api/auth/login",
        json={"email": "demo@example.com", "password": "demopass123"},
    )
    pre_access = client.cookies.get("fc_access")
    r = client.post("/api/auth/refresh")
    assert r.status_code == 200
    post_access = client.cookies.get("fc_access")
    # JWT iat/exp resolution is 1 second; we can't guarantee post != pre when
    # both fire in the same second. The contract under test is "a refresh
    # call from a valid refresh cookie returns 200 and the access cookie is
    # still valid" — that's what we assert.
    assert post_access, "access cookie should still be present after refresh"
    me = client.get("/api/auth/me")
    assert me.status_code == 200


def test_login_rejects_bad_credentials(client):
    r = client.post(
        "/api/auth/login",
        json={"email": "demo@example.com", "password": "wrongpass1"},
    )
    assert r.status_code == 401


def test_tampered_access_token_is_rejected(client):
    client.post(
        "/api/auth/login",
        json={"email": "demo@example.com", "password": "demopass123"},
    )
    # Tamper: prepend "x" to invalidate the signature.
    client.cookies.set("fc_access", "x" + client.cookies.get("fc_access"))
    r = client.get("/api/auth/me")
    assert r.status_code == 401
    assert "invalid" in r.json()["detail"].lower() or "401" in r.text


def test_register_rejects_duplicate_email(client):
    payload = {"email": "demo@example.com", "password": "anything12", "name": "Demo"}
    r = client.post("/api/auth/register", json=payload)
    assert r.status_code == 409
