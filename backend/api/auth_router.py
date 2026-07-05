"""HTTP-only cookie auth endpoints.

These replace the localStorage / sessionStorage token path on the frontend.
On successful login/register the backend sets two cookies:
  * fc_access  — short-lived (15 min default), sent on every request
  * fc_refresh — long-lived (14 days default), scoped to /api/auth

The frontend never sees the JWTs; it just calls these endpoints and uses
the cookies that come back via Set-Cookie. CORS configuration in
core/config.py must include allow_credentials=true for this to work.

NOTE: This module deliberately keeps the user store stub-ish — it relies on
the same hardcoded sample user set the main app uses elsewhere. When you
wire a real user table, swap `_authenticate` for a database lookup.
"""
from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Response, status
from pydantic import BaseModel, EmailStr, Field

from core.auth_cookies import (
    ACCESS_COOKIE,
    REFRESH_COOKIE,
    clear_session,
    current_user,
    issue_session,
    refresh_user,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/auth", tags=["Auth"])


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=6)


class RegisterRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=8)
    name: str = Field(..., min_length=1)


class AuthBody(BaseModel):
    """Body returned alongside the Set-Cookie headers. Excludes the JWT
    itself — the frontend reads everything it needs from `user`."""

    user: dict
    message: str = "ok"


# ---------------------------------------------------------------------------
# User store — SQLite via SQLAlchemy 2.0 (cf. core.db)
# ---------------------------------------------------------------------------


# Use bcrypt directly — passlib's import-time self-check trips on newer bcrypt
# binaries (rejects internal 73-byte test password). bcrypt's own API is fine.
def _hash_password(plain: str) -> str:
    import bcrypt
    # bcrypt rejects passwords > 72 bytes; truncate to be safe.
    raw = plain.encode("utf-8")[:72]
    return bcrypt.hashpw(raw, bcrypt.gensalt(rounds=12)).decode("utf-8")


def _verify_password(plain: str, hashed: str) -> bool:
    import bcrypt
    try:
        return bcrypt.checkpw(plain.encode("utf-8")[:72], hashed.encode("utf-8"))
    except Exception:
        return False


def _authenticate(email: str, password: str) -> Optional[dict]:
    from core.db import get_user_by_email
    u = get_user_by_email(email)
    if not u:
        return None
    if _verify_password(password, u.password_hash):
        return u.to_public()
    return None


def _register(email: str, password: str, name: str) -> dict:
    """Create a user in the SQLite users table.

    Raises 409 if the email is already taken (unique constraint).
    """
    from core.db import create_user, get_user_by_email
    if get_user_by_email(email) is not None:
        raise HTTPException(status_code=409, detail="Email already registered")
    try:
        u = create_user(
            email=email,
            password_hash=_hash_password(password),
            name=name,
            role="user",
        )
        return u.to_public()
    except Exception as e:
        # SQLAlchemy IntegrityError → 409 (race between the check and the insert)
        if "UNIQUE constraint" in str(e) or "unique" in str(e).lower():
            raise HTTPException(status_code=409, detail="Email already registered")
        logger.error(f"register failed: {e}")
        raise HTTPException(status_code=500, detail="Registration failed")


def _get_user_public(user_id: str, role_hint: str = "user") -> dict:
    """Charge le user depuis la DB. Fallback léger si absent (cookie orphelin
    après suppression) : renvoie {id, role} d'après les claims."""
    from core.db import get_user_by_id
    u = get_user_by_id(user_id)
    if u is None:
        return {"id": user_id, "role": role_hint}
    return u.to_public()


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@router.post("/register", response_model=AuthBody, status_code=201)
def register(payload: RegisterRequest, response: Response):
    """Create a new user and issue an httpOnly session.

    Returns the public user payload; the actual session lives entirely in
    the Set-Cookie headers attached to this response.
    """
    user = _register(payload.email, payload.password, payload.name)
    issue_session(response, user_id=user["id"], role=user["role"])
    return AuthBody(user=user, message="registered")


@router.post("/login", response_model=AuthBody)
def login(payload: LoginRequest, response: Response):
    user = _authenticate(payload.email, payload.password)
    if not user:
        # Constant-time-ish: never reveal whether the email exists.
        raise HTTPException(status_code=401, detail="Invalid credentials")
    issue_session(response, user_id=user["id"], role=user["role"])
    return AuthBody(user=user, message="logged in")


@router.post("/logout", status_code=204)
def logout(response: Response):
    clear_session(response)


@router.post("/refresh", response_model=AuthBody)
def refresh(response: Response, claims: dict = Depends(refresh_user)):
    """Mint a new access cookie from a valid refresh cookie."""
    user_id = claims["sub"]
    role = claims.get("role", "user")
    user = _get_user_public(user_id, role_hint=role)
    issue_session(response, user_id=user_id, role=user.get("role", role))
    return AuthBody(user=user, message="refreshed")


@router.get("/me", response_model=AuthBody)
def me(claims: dict = Depends(current_user)):
    """Return whoever the cookie says we are. Useful for the frontend to
    hydrate the auth store after a hard reload."""
    user = _get_user_public(claims["sub"], role_hint=claims.get("role", "user"))
    return AuthBody(user=user, message="ok")
