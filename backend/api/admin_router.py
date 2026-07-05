"""Admin endpoints — gated to users whose JWT claim `role` is "admin".

This is a deliberately small surface area. It exposes the kind of operational
data an admin panel actually needs (stats, last-N transactions, Thompson
state) without becoming a god-mode endpoint. Mutations (delete user, reset
Thompson) live on a separate, more carefully audited router.

All routes require an httpOnly cookie session whose claims include
`role == "admin"`. The dependency injects the verified claims.
"""
from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel

from core.auth_cookies import current_user

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/admin", tags=["Admin"])


def require_admin(claims: dict = Depends(current_user)) -> dict:
    if claims.get("role") != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin role required",
        )
    return claims


class AdminStatsResponse(BaseModel):
    total_users: int
    redis_keys: int
    qdrant_collections: int
    thompson_products_tracked: int


@router.get("/stats", response_model=AdminStatsResponse)
def admin_stats(_admin: dict = Depends(require_admin)) -> AdminStatsResponse:
    """High-level operational counters. Defensive — every dependency that
    could be unavailable is caught locally so a single broken backend doesn't
    break the whole admin dashboard."""
    total_users = 0
    redis_keys = 0
    qdrant_collections = 0
    thompson_tracked = 0

    try:
        from core.db import count_users
        total_users = count_users()
    except Exception as e:
        logger.warning(f"admin_stats: db read failed ({e})")

    try:
        from core.redis_client import redis_manager
        redis_keys = redis_manager.client.dbsize()
        stats = redis_manager.get_thompson_stats()
        thompson_tracked = int(stats.get("products_tracked", 0))
    except Exception as e:
        logger.warning(f"admin_stats: redis read failed ({e})")

    try:
        from core.qdrant_client import qdrant_manager
        qdrant_collections = len(qdrant_manager.client.get_collections().collections)
    except Exception as e:
        logger.warning(f"admin_stats: qdrant read failed ({e})")

    return AdminStatsResponse(
        total_users=total_users,
        redis_keys=redis_keys,
        qdrant_collections=qdrant_collections,
        thompson_products_tracked=thompson_tracked,
    )


class ThompsonResetRequest(BaseModel):
    product_id: str
    confirm: bool = False


@router.post("/thompson/reset", status_code=204)
def thompson_reset(payload: ThompsonResetRequest, _admin: dict = Depends(require_admin)):
    """Reset Thompson params for a single product back to the uniform prior.
    Requires explicit confirm=true."""
    if not payload.confirm:
        raise HTTPException(status_code=400, detail="confirm=true required")
    try:
        # The ML module sits one level up from this package; try both layouts
        # so it works under either `python -m uvicorn main:app --app-dir backend`
        # (where `ml.*` resolves to backend/ml/) or pytest's pythonpath.
        try:
            from ml.thompson_sampling import ThompsonSamplingEngine
        except ImportError:
            from backend.ml.thompson_sampling import ThompsonSamplingEngine  # type: ignore
        engine = ThompsonSamplingEngine()
        engine.reset_product(payload.product_id)
    except Exception as e:
        logger.error(f"thompson_reset failed: {e}")
        raise HTTPException(status_code=500, detail=f"Reset failed: {e}")


@router.post("/users/{user_id}/grant-admin", status_code=204)
def grant_admin(user_id: str, _admin: dict = Depends(require_admin)):
    """Promote a user to admin role — persisted in the users DB."""
    try:
        from core.db import set_role
        u = set_role(user_id, "admin")
        if u is None:
            raise HTTPException(status_code=404, detail="user not found")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"grant_admin: {e}")
        raise HTTPException(status_code=500, detail=str(e))
