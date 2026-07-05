"""Observability primitives — structured logging, Prometheus metrics, Sentry.

This module is import-safe even when the optional dependencies aren't
installed: each helper guards its third-party import and degrades to a
no-op so the rest of the system keeps running.

Activated by environment variables (also exposed via core.config.settings):

  LOG_FORMAT      "json" → emit JSON lines; "text" → human-readable (default)
  LOG_LEVEL       "info" / "debug" / "warning" (default "info")
  SENTRY_DSN      enable Sentry when set
  SENTRY_ENV      environment tag passed to Sentry (default "development")
  METRICS_ENABLED "true" → mount Prometheus /metrics (default "true")
"""
from __future__ import annotations

import logging
import os
import sys
from typing import Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Structured logging
# ---------------------------------------------------------------------------


def configure_logging(level: str = "INFO", fmt: str = "text") -> None:
    """Wire up the root logger. Call once at process start.

    Idempotent: clears existing handlers so reload (e.g. uvicorn --reload)
    doesn't stack duplicates.
    """
    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)

    handler = logging.StreamHandler(sys.stdout)

    if fmt.lower() == "json":
        try:
            from pythonjsonlogger import jsonlogger
            formatter = jsonlogger.JsonFormatter(
                fmt="%(asctime)s %(levelname)s %(name)s %(message)s",
                rename_fields={"asctime": "ts", "levelname": "level"},
            )
        except ImportError:
            # Fall back to text if python-json-logger isn't installed.
            formatter = logging.Formatter(
                "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
            )
    else:
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )

    handler.setFormatter(formatter)
    root.addHandler(handler)
    root.setLevel(getattr(logging, level.upper(), logging.INFO))


# ---------------------------------------------------------------------------
# Sentry
# ---------------------------------------------------------------------------


def init_sentry(dsn: Optional[str], environment: str = "development") -> bool:
    """Initialise Sentry if a DSN is provided. Returns True on success."""
    if not dsn:
        return False
    try:
        import sentry_sdk
        from sentry_sdk.integrations.fastapi import FastApiIntegration
        from sentry_sdk.integrations.starlette import StarletteIntegration

        sentry_sdk.init(
            dsn=dsn,
            environment=environment,
            integrations=[FastApiIntegration(), StarletteIntegration()],
            # 10% traces by default — tune via env.
            traces_sample_rate=float(os.environ.get("SENTRY_TRACES_RATE", "0.1")),
            profiles_sample_rate=float(os.environ.get("SENTRY_PROFILES_RATE", "0.0")),
            send_default_pii=False,
        )
        logger.info(f"Sentry initialised (env={environment})")
        return True
    except ImportError:
        logger.warning("sentry-sdk not installed — error tracking disabled")
        return False
    except Exception as e:
        logger.warning(f"Sentry init failed: {e}")
        return False


# ---------------------------------------------------------------------------
# Prometheus
# ---------------------------------------------------------------------------


# Idempotency guard: prometheus_client uses a global REGISTRY, so re-running
# init_prometheus on the same process (test reloads, uvicorn --reload) raises
# "Duplicated timeseries". We track init state and short-circuit subsequent
# calls without re-registering collectors.
_PROMETHEUS_INITIALISED = False


def init_prometheus(app) -> bool:
    """Instrument the FastAPI app with Prometheus + expose /metrics.

    Uses prometheus-fastapi-instrumentator, which is the standard wrapper for
    request count / latency / in-progress histograms. Custom metrics can be
    added by importing prometheus_client.Counter / Histogram and incrementing
    them from the agent code.

    Idempotent — safe to call twice in the same process (e.g. test reloads).
    """
    global _PROMETHEUS_INITIALISED
    if _PROMETHEUS_INITIALISED:
        return True
    try:
        from prometheus_fastapi_instrumentator import Instrumentator

        instrumentator = Instrumentator(
            should_group_status_codes=True,
            should_ignore_untemplated=True,
            should_respect_env_var=False,
            should_instrument_requests_inprogress=True,
            inprogress_name="api_inprogress_requests",
            inprogress_labels=True,
            excluded_handlers=["/api/health", "/metrics", "/api/docs", "/api/redoc"],
        )
        instrumentator.instrument(app).expose(app, endpoint="/metrics", include_in_schema=False)
        _PROMETHEUS_INITIALISED = True
        logger.info("Prometheus /metrics endpoint exposed")
        return True
    except ImportError:
        logger.warning("prometheus-fastapi-instrumentator not installed — metrics disabled")
        return False
    except ValueError as e:
        # "Duplicated timeseries" can happen on hot-reload — mark as ready.
        if "Duplicated" in str(e):
            _PROMETHEUS_INITIALISED = True
            logger.info("Prometheus instrumentation already registered (hot reload)")
            return True
        logger.warning(f"Prometheus init failed: {e}")
        return False
    except Exception as e:
        logger.warning(f"Prometheus init failed: {e}")
        return False
