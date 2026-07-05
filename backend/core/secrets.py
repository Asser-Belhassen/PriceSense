"""Pluggable secrets-manager abstraction.

Backends:
  * `env`     (default) — read from os.environ / .env
  * `vault`              — HashiCorp Vault KV v2
  * `aws-sm`             — AWS Secrets Manager
  * `doppler`            — Doppler REST API

Selection is driven by the `SECRETS_BACKEND` env var. All backends export the
same surface:
    secrets.get("MY_KEY", default=None) -> str | None
    secrets.require("MY_KEY")           -> str       (raises if missing)
    secrets.refresh()                   -> None      (re-fetch / clear cache)

The intent is that `core/config.py` calls `secrets.get(...)` for sensitive
values (API keys, signing secrets) instead of reading os.environ directly,
so a deployment can swap in Vault without touching the Settings class.

For local dev / tests, the env backend is sufficient and free of network IO.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from typing import Optional, Protocol

logger = logging.getLogger(__name__)


class SecretsBackend(Protocol):
    def get(self, key: str, default: Optional[str] = None) -> Optional[str]: ...
    def refresh(self) -> None: ...


# ---------------------------------------------------------------------------
# Env backend (default)
# ---------------------------------------------------------------------------


class EnvBackend:
    """Reads from os.environ. Honors a process-level cache invalidated by
    `refresh()` so callers can force a reread after e.g. SIGHUP."""

    def __init__(self) -> None:
        self._cache: dict[str, str] = {}
        self._lock = threading.Lock()

    def get(self, key: str, default: Optional[str] = None) -> Optional[str]:
        with self._lock:
            if key in self._cache:
                return self._cache[key]
            value = os.environ.get(key, default)
            if value is not None:
                self._cache[key] = value
            return value

    def refresh(self) -> None:
        with self._lock:
            self._cache.clear()


# ---------------------------------------------------------------------------
# Vault KV v2 backend
# ---------------------------------------------------------------------------


class VaultBackend:
    """HashiCorp Vault KV v2 reader.

    Required env:
      VAULT_ADDR     e.g. https://vault.internal:8200
      VAULT_TOKEN    short-lived service token (rotate via approle)
      VAULT_PATH     KV path prefix, e.g. "kv/data/fincommerce/prod"
    """

    def __init__(self) -> None:
        self._addr = os.environ["VAULT_ADDR"]
        self._token = os.environ["VAULT_TOKEN"]
        self._path = os.environ.get("VAULT_PATH", "kv/data/fincommerce")
        self._cache: dict[str, str] = {}
        self._cached_at: float = 0.0
        self._ttl_s = float(os.environ.get("VAULT_CACHE_TTL", "60"))
        self._lock = threading.Lock()

    def _fetch_all(self) -> dict[str, str]:
        import requests
        url = f"{self._addr.rstrip('/')}/v1/{self._path}"
        r = requests.get(url, headers={"X-Vault-Token": self._token}, timeout=5)
        r.raise_for_status()
        # KV v2 nests under data.data.
        return r.json().get("data", {}).get("data", {}) or {}

    def get(self, key: str, default: Optional[str] = None) -> Optional[str]:
        with self._lock:
            now = time.time()
            if now - self._cached_at > self._ttl_s:
                try:
                    self._cache = self._fetch_all()
                    self._cached_at = now
                except Exception as e:
                    logger.warning(f"Vault fetch failed, using stale cache: {e}")
            return self._cache.get(key, os.environ.get(key, default))

    def refresh(self) -> None:
        with self._lock:
            self._cached_at = 0.0


# ---------------------------------------------------------------------------
# AWS Secrets Manager backend
# ---------------------------------------------------------------------------


class AwsSecretsManagerBackend:
    """AWS Secrets Manager reader.

    Each `get(key)` call assumes the secret is stored under
    `${AWS_SECRETS_PREFIX}/${key}` as a string. Use a JSON secret + key
    selector if you prefer one secret per environment.
    """

    def __init__(self) -> None:
        import boto3  # type: ignore
        self._client = boto3.client(
            "secretsmanager",
            region_name=os.environ.get("AWS_REGION", "us-east-1"),
        )
        self._prefix = os.environ.get("AWS_SECRETS_PREFIX", "fincommerce")
        self._cache: dict[str, str] = {}
        self._lock = threading.Lock()

    def get(self, key: str, default: Optional[str] = None) -> Optional[str]:
        with self._lock:
            if key in self._cache:
                return self._cache[key]
            name = f"{self._prefix}/{key}"
            try:
                resp = self._client.get_secret_value(SecretId=name)
                value = resp.get("SecretString")
                if value is not None:
                    self._cache[key] = value
                    return value
            except Exception as e:
                logger.warning(f"AWS SM read failed for {name}: {e}")
            return os.environ.get(key, default)

    def refresh(self) -> None:
        with self._lock:
            self._cache.clear()


# ---------------------------------------------------------------------------
# Doppler backend
# ---------------------------------------------------------------------------


class DopplerBackend:
    """Doppler REST API reader.

    Required env:
      DOPPLER_TOKEN    service token
      DOPPLER_PROJECT  e.g. fincommerce
      DOPPLER_CONFIG   e.g. prd, stg
    """

    def __init__(self) -> None:
        self._token = os.environ["DOPPLER_TOKEN"]
        self._project = os.environ.get("DOPPLER_PROJECT", "fincommerce")
        self._config = os.environ.get("DOPPLER_CONFIG", "dev")
        self._cache: dict[str, str] = {}
        self._cached_at: float = 0.0
        self._ttl_s = float(os.environ.get("DOPPLER_CACHE_TTL", "60"))
        self._lock = threading.Lock()

    def _fetch_all(self) -> dict[str, str]:
        import base64
        import requests
        url = "https://api.doppler.com/v3/configs/config/secrets"
        params = {"project": self._project, "config": self._config}
        auth = base64.b64encode(f"{self._token}:".encode()).decode()
        r = requests.get(url, params=params, headers={"Authorization": f"Basic {auth}"}, timeout=5)
        r.raise_for_status()
        secrets = r.json().get("secrets", {})
        # Doppler returns {NAME: {raw: "...", computed: "..."}}
        return {k: v.get("computed", v.get("raw", "")) for k, v in secrets.items()}

    def get(self, key: str, default: Optional[str] = None) -> Optional[str]:
        with self._lock:
            now = time.time()
            if now - self._cached_at > self._ttl_s:
                try:
                    self._cache = self._fetch_all()
                    self._cached_at = now
                except Exception as e:
                    logger.warning(f"Doppler fetch failed, using stale cache: {e}")
            return self._cache.get(key, os.environ.get(key, default))

    def refresh(self) -> None:
        with self._lock:
            self._cached_at = 0.0


# ---------------------------------------------------------------------------
# Facade
# ---------------------------------------------------------------------------


def _select_backend() -> SecretsBackend:
    name = os.environ.get("SECRETS_BACKEND", "env").lower()
    try:
        if name == "vault":
            return VaultBackend()
        if name in ("aws-sm", "aws", "secretsmanager"):
            return AwsSecretsManagerBackend()
        if name == "doppler":
            return DopplerBackend()
    except Exception as e:
        logger.warning(f"Secrets backend '{name}' init failed ({e}); falling back to env")
    return EnvBackend()


_backend: SecretsBackend = _select_backend()


def get(key: str, default: Optional[str] = None) -> Optional[str]:
    return _backend.get(key, default)


def require(key: str) -> str:
    value = _backend.get(key)
    if value is None or value == "":
        raise RuntimeError(f"Required secret '{key}' not configured")
    return value


def refresh() -> None:
    _backend.refresh()


def reset_backend_for_testing() -> None:
    """Test helper — re-evaluate SECRETS_BACKEND. Don't call in production code."""
    global _backend
    _backend = _select_backend()
