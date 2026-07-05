"""HTTP-only cookie session helpers.

Single source of truth for setting / clearing / verifying the auth cookies
issued by the backend. Cookies are httpOnly + SameSite=Lax so they survive
top-level navigation but are unreadable to JS — defends against the XSS
exfiltration vector that the in-browser sessionStorage token still has.

The current implementation uses signed JWTs as the cookie payload. When the
project adds a sessions table, swap `_create_token` / `_verify_token` for a
database lookup.
"""
from __future__ import annotations

import logging
import os
import time
from typing import Optional

from fastapi import HTTPException, Request, Response, status

logger = logging.getLogger(__name__)

# JWT signing key — must be set in production. We refuse to issue tokens with
# the dev default in any environment where APP_ENV != "development".
_SECRET = os.environ.get("AUTH_SECRET_KEY")
_DEV_FALLBACK_SECRET = "dev-only-do-not-use-in-prod"

ACCESS_COOKIE = "fc_access"
REFRESH_COOKIE = "fc_refresh"

ACCESS_TTL_SECONDS = int(os.environ.get("AUTH_ACCESS_TTL", "900"))           # 15 min
REFRESH_TTL_SECONDS = int(os.environ.get("AUTH_REFRESH_TTL", "1209600"))     # 14 days

# Secure flag: forces HTTPS-only cookies. In development we default to off so
# localhost (http://) works; in any other APP_ENV we default to on.
_APP_ENV = os.environ.get("APP_ENV", "development").lower()
_COOKIE_SECURE_DEFAULT = "false" if _APP_ENV == "development" else "true"
_COOKIE_SECURE = os.environ.get("AUTH_COOKIE_SECURE", _COOKIE_SECURE_DEFAULT).lower() != "false"
_COOKIE_SAMESITE = os.environ.get("AUTH_COOKIE_SAMESITE", "lax")
_COOKIE_DOMAIN = os.environ.get("AUTH_COOKIE_DOMAIN") or None


def _secret() -> str:
    env = os.environ.get("APP_ENV", "development").lower()
    if _SECRET:
        return _SECRET
    if env != "development":
        raise RuntimeError(
            "AUTH_SECRET_KEY must be set outside development. Refusing to "
            "sign tokens with the dev fallback in env=" + env
        )
    return _DEV_FALLBACK_SECRET


def _create_token(subject: str, ttl_seconds: int, claims: Optional[dict] = None) -> str:
    from jose import jwt  # python-jose is already in backend/requirements.txt

    payload = {
        "sub": subject,
        "iat": int(time.time()),
        "exp": int(time.time()) + ttl_seconds,
    }
    if claims:
        payload.update(claims)
    return jwt.encode(payload, _secret(), algorithm="HS256")


def _verify_token(token: str) -> dict:
    from jose import jwt, JWTError

    try:
        return jwt.decode(token, _secret(), algorithms=["HS256"])
    except JWTError as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid session: {e}",
            headers={"WWW-Authenticate": "Bearer"},
        )


def issue_session(response: Response, user_id: str, role: str = "user") -> dict:
    """Set httpOnly access + refresh cookies on `response`.

    Returns the access claims so callers can include them in the JSON body
    if they want (the frontend uses the cookies, not the body).
    """
    access_claims = {"role": role, "typ": "access"}
    refresh_claims = {"role": role, "typ": "refresh"}
    access = _create_token(user_id, ACCESS_TTL_SECONDS, access_claims)
    refresh = _create_token(user_id, REFRESH_TTL_SECONDS, refresh_claims)

    common = {
        "httponly": True,
        "secure": _COOKIE_SECURE,
        "samesite": _COOKIE_SAMESITE,
        "domain": _COOKIE_DOMAIN,
        "path": "/",
    }

    response.set_cookie(ACCESS_COOKIE, access, max_age=ACCESS_TTL_SECONDS, **common)
    # Refresh cookie scoped to the refresh endpoint so it isn't sent on every
    # request — small but meaningful CSRF surface reduction.
    response.set_cookie(
        REFRESH_COOKIE,
        refresh,
        max_age=REFRESH_TTL_SECONDS,
        **{**common, "path": "/api/auth"},
    )
    return {"sub": user_id, **access_claims, "exp": int(time.time()) + ACCESS_TTL_SECONDS}


def clear_session(response: Response) -> None:
    """Expire both cookies. Send on logout."""
    common = {
        "domain": _COOKIE_DOMAIN,
        "secure": _COOKIE_SECURE,
        "samesite": _COOKIE_SAMESITE,
        "httponly": True,
    }
    response.delete_cookie(ACCESS_COOKIE, path="/", **common)
    response.delete_cookie(REFRESH_COOKIE, path="/api/auth", **common)


def current_user(request: Request) -> dict:
    """FastAPI dependency: extract the access claims from the cookie.

    Raises 401 if the cookie is missing or the JWT is invalid/expired.
    """
    token = request.cookies.get(ACCESS_COOKIE)
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated",
            headers={"WWW-Authenticate": "Bearer"},
        )
    claims = _verify_token(token)
    if claims.get("typ") != "access":
        raise HTTPException(status_code=401, detail="Wrong token type")
    return claims


def refresh_user(request: Request) -> dict:
    """FastAPI dependency: extract the refresh claims from the refresh cookie."""
    token = request.cookies.get(REFRESH_COOKIE)
    if not token:
        raise HTTPException(status_code=401, detail="No refresh token")
    claims = _verify_token(token)
    if claims.get("typ") != "refresh":
        raise HTTPException(status_code=401, detail="Wrong token type")
    return claims
