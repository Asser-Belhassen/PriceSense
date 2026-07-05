"""Tests for the role-gated admin router.

Covers:
  * unauthenticated requests get 401
  * non-admin users get 403
  * admin users can read /api/admin/stats
  * thompson/reset requires confirm=true
  * grant-admin promotes the in-memory user record
"""
from __future__ import annotations

import os

import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("APP_ENV", "development")

import main  # noqa: E402

pytestmark = pytest.mark.integration


@pytest.fixture()
def client():
    return TestClient(main.app)


def _login_as(client, email: str, password: str) -> None:
    r = client.post("/api/auth/login", json={"email": email, "password": password})
    assert r.status_code == 200, r.text


def test_unauthenticated_admin_stats_401(client):
    r = client.get("/api/admin/stats")
    assert r.status_code == 401


def test_non_admin_user_blocked_with_403(client):
    _login_as(client, "demo@example.com", "demopass123")
    r = client.get("/api/admin/stats")
    assert r.status_code == 403
    assert "admin" in r.json()["detail"].lower()


def test_admin_can_read_stats(client):
    _login_as(client, "admin@example.com", "adminpass123")
    r = client.get("/api/admin/stats")
    assert r.status_code == 200, r.text
    body = r.json()
    for key in ("total_users", "redis_keys", "qdrant_collections", "thompson_products_tracked"):
        assert key in body
        assert isinstance(body[key], int)


def test_thompson_reset_requires_confirm(client):
    _login_as(client, "admin@example.com", "adminpass123")
    r = client.post(
        "/api/admin/thompson/reset",
        json={"product_id": "PROD_X", "confirm": False},
    )
    assert r.status_code == 400


def test_thompson_reset_succeeds_with_confirm(client):
    _login_as(client, "admin@example.com", "adminpass123")
    r = client.post(
        "/api/admin/thompson/reset",
        json={"product_id": "PROD_TEST_RESET", "confirm": True},
    )
    assert r.status_code == 204


def test_grant_admin_promotes_user(client):
    # Create a fresh non-admin user, then promote them via admin endpoint.
    client.post(
        "/api/auth/register",
        json={"email": "promote@example.com", "password": "longpass1", "name": "Promote"},
    )
    # Switch to admin session.
    client.cookies.clear()
    _login_as(client, "admin@example.com", "adminpass123")

    # Look up the new user's id from the in-memory store.
    from api.auth_router import _FAKE_USERS
    new_id = _FAKE_USERS["promote@example.com"]["id"]

    r = client.post(f"/api/admin/users/{new_id}/grant-admin")
    assert r.status_code == 204
    assert _FAKE_USERS["promote@example.com"]["role"] == "admin"


def test_grant_admin_404_for_unknown_user(client):
    _login_as(client, "admin@example.com", "adminpass123")
    r = client.post("/api/admin/users/nonexistent_id/grant-admin")
    assert r.status_code == 404
