"""
Redis Store for PriceSense
Trace storage, Thompson Sampling state, and rate limiting
"""
import redis
from redis.client import Redis
import json
from typing import Optional, Union
from functools import lru_cache

from app.core.config import settings


class RedisStore:
    """Redis client wrapper for PriceSense operations"""

    def __init__(self):
        """Initialize Redis connection"""
        self.client: Optional[Redis] = None
        self.available = False

        try:
            self.client = redis.from_url(
                settings.REDIS_URL,
                decode_responses=True,
                socket_connect_timeout=2,
                socket_timeout=2
            )
            # Test connection
            self.client.ping()
            self.available = True
        except Exception as e:
            print(f"Redis connection failed: {e}. Running without Redis.")
            self.client = None
            self.available = False

    def setex(self, key: str, seconds: int, value: str) -> bool:
        """Set key with expiration"""
        if not self.available or not self.client:
            return False
        try:
            self.client.setex(key, seconds, value)
            return True
        except Exception:
            return False

    def get(self, key: str) -> Optional[str]:
        """Get value by key"""
        if not self.available or not self.client:
            return None
        try:
            result = self.client.get(key)
            return str(result) if result is not None else None
        except Exception:
            return None

    def lpush(self, key: str, value: str) -> bool:
        """Push to list (left)"""
        if not self.available or not self.client:
            return False
        try:
            self.client.lpush(key, value)
            return True
        except Exception:
            return False

    def lrange(self, key: str, start: int, end: int) -> list[str]:
        """Get range from list"""
        if not self.available or not self.client:
            return []
        try:
            result = self.client.lrange(key, start, end)  # type: ignore
            return [str(item) for item in result] if result else []
        except Exception:
            return []

    def ltrim(self, key: str, start: int, end: int) -> bool:
        """Trim list"""
        if not self.available or not self.client:
            return False
        try:
            self.client.ltrim(key, start, end)
            return True
        except Exception:
            return False

    def expire(self, key: str, seconds: int) -> bool:
        """Set expiration"""
        if not self.available or not self.client:
            return False
        try:
            self.client.expire(key, seconds)
            return True
        except Exception:
            return False

    def incr(self, key: str) -> int:
        """Increment counter"""
        if not self.available or not self.client:
            return 0
        try:
            result = self.client.incr(key)  # type: ignore
            return int(result) if result is not None else 0
        except Exception:
            return 0

    def delete(self, key: str) -> bool:
        """Delete key"""
        if not self.available or not self.client:
            return False
        try:
            self.client.delete(key)
            return True
        except Exception:
            return False

    # Thompson Sampling operations
    def update_thompson_arm(self, product_id: str, success: bool) -> dict:
        """
        Update Thompson Sampling alpha/beta for a product

        Args:
            product_id: Product identifier
            success: Whether the interaction was successful (rewarding)

        Returns:
            Updated alpha and beta values
        """
        if not self.available:
            return {"alpha": 1, "beta": 1}

        try:
            alpha_key = f"thompson:{product_id}:alpha"
            beta_key = f"thompson:{product_id}:beta"

            if success:
                alpha = self.incr(alpha_key)
            else:
                beta = self.incr(beta_key)

            # Get both values
            alpha = int(self.get(alpha_key) or 1)
            beta = int(self.get(beta_key) or 1)

            # Set expiration (90 days)
            self.expire(alpha_key, 90 * 24 * 60 * 60)
            self.expire(beta_key, 90 * 24 * 60 * 60)

            return {"alpha": alpha, "beta": beta}
        except Exception:
            return {"alpha": 1, "beta": 1}

    def get_thompson_arm(self, product_id: str) -> dict:
        """Get Thompson Sampling parameters for a product"""
        if not self.available:
            return {"alpha": 1, "beta": 1}

        try:
            alpha_key = f"thompson:{product_id}:alpha"
            beta_key = f"thompson:{product_id}:beta"

            alpha = int(self.get(alpha_key) or 1)
            beta = int(self.get(beta_key) or 1)

            return {"alpha": alpha, "beta": beta}
        except Exception:
            return {"alpha": 1, "beta": 1}


@lru_cache()
def get_redis_store() -> RedisStore:
    """Get cached Redis store instance"""
    return RedisStore()
