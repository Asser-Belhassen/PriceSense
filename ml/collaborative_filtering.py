"""Thin re-export of the canonical CollaborativeFilter implementation.

The real module lives at `backend/collaborative_filtering.py`. This shim
exists to keep historical imports like `from ml.collaborative_filtering
import CollaborativeFilter` working without forking the implementation.
"""
from __future__ import annotations

import sys
from pathlib import Path

_backend_dir = Path(__file__).resolve().parent.parent / "backend"
if str(_backend_dir) not in sys.path:
    sys.path.insert(0, str(_backend_dir))

from collaborative_filtering import CollaborativeFilter  # noqa: E402, F401

__all__ = ["CollaborativeFilter"]
