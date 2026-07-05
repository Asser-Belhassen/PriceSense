#!/usr/bin/env python3
"""Qdrant snapshot creator + downloader.

Iterates the configured collections, calls Qdrant's snapshot API for each, and
downloads the produced files into a timestamped directory under DATA_BACKUP_DIR
(default `data/backups/qdrant/<UTC-ISO-timestamp>/`).

Designed to be safe to run repeatedly (cron, k8s CronJob, GitHub Actions
schedule). Exits non-zero if any collection snapshot fails so the surrounding
scheduler can alert.

Usage:
    python backend/scripts/backup_qdrant.py
    QDRANT_HOST=qdrant python backup_qdrant.py
    DATA_BACKUP_DIR=/var/backups/qdrant python backup_qdrant.py
"""
from __future__ import annotations

import argparse
import datetime as dt
import logging
import os
import sys
from pathlib import Path
from typing import Iterable

import requests

# Allow `python backup_qdrant.py` from anywhere — find the backend root.
_BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BACKEND_DIR))

from core.config import settings  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("qdrant-backup")


def _qdrant_base_url() -> str:
    return f"http://{settings.qdrant_host}:{settings.qdrant_port}"


def _headers() -> dict:
    if settings.qdrant_api_key:
        return {"api-key": settings.qdrant_api_key}
    return {}


def collections() -> Iterable[str]:
    return [
        settings.qdrant_collection_products,
        settings.qdrant_collection_users,
        settings.qdrant_collection_financial_kb,
        settings.qdrant_collection_transactions,
    ]


def create_snapshot(collection: str) -> str:
    """POST /collections/{name}/snapshots → returns the new snapshot file name."""
    url = f"{_qdrant_base_url()}/collections/{collection}/snapshots"
    log.info(f"→ Creating snapshot for {collection!r}")
    r = requests.post(url, headers=_headers(), timeout=120)
    r.raise_for_status()
    data = r.json()
    name = data.get("result", {}).get("name")
    if not name:
        raise RuntimeError(f"No snapshot name returned for {collection}: {data}")
    return name


def download_snapshot(collection: str, snapshot_name: str, dest_dir: Path) -> Path:
    """GET /collections/{name}/snapshots/{snap} → writes binary to dest_dir."""
    url = f"{_qdrant_base_url()}/collections/{collection}/snapshots/{snapshot_name}"
    dest = dest_dir / f"{collection}__{snapshot_name}"
    log.info(f"  ↳ downloading → {dest.name}")
    with requests.get(url, headers=_headers(), stream=True, timeout=600) as r:
        r.raise_for_status()
        with dest.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)
    return dest


def cleanup_remote(collection: str, snapshot_name: str) -> None:
    """Delete the on-server snapshot after we've downloaded it locally."""
    url = f"{_qdrant_base_url()}/collections/{collection}/snapshots/{snapshot_name}"
    try:
        r = requests.delete(url, headers=_headers(), timeout=60)
        r.raise_for_status()
        log.info(f"  ↳ removed remote snapshot {snapshot_name}")
    except Exception as e:
        log.warning(f"  ↳ could not delete remote snapshot: {e}")


def prune_old_backups(root: Path, keep: int) -> None:
    """Keep only the `keep` most recent backup directories."""
    if keep <= 0:
        return
    dirs = sorted([p for p in root.iterdir() if p.is_dir()], reverse=True)
    for old in dirs[keep:]:
        try:
            for child in old.iterdir():
                child.unlink(missing_ok=True)
            old.rmdir()
            log.info(f"Pruned old backup: {old.name}")
        except Exception as e:
            log.warning(f"Could not prune {old}: {e}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Snapshot all Qdrant collections.")
    parser.add_argument(
        "--out",
        default=os.environ.get("DATA_BACKUP_DIR", str(_BACKEND_DIR.parent / "data" / "backups" / "qdrant")),
        help="Local directory under which timestamped snapshot dirs are created.",
    )
    parser.add_argument(
        "--keep",
        type=int,
        default=int(os.environ.get("BACKUP_RETAIN", "14")),
        help="How many backup directories to keep (older are pruned).",
    )
    parser.add_argument(
        "--no-delete-remote",
        action="store_true",
        help="Leave snapshots on the Qdrant server after download.",
    )
    args = parser.parse_args()

    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest = root / stamp
    dest.mkdir(parents=True, exist_ok=True)
    log.info(f"Backup destination: {dest}")

    failures = 0
    for col in collections():
        try:
            snap = create_snapshot(col)
            download_snapshot(col, snap, dest)
            if not args.no_delete_remote:
                cleanup_remote(col, snap)
        except Exception as e:
            log.error(f"❌ {col}: {e}")
            failures += 1

    prune_old_backups(root, keep=args.keep)

    if failures:
        log.error(f"Backup completed with {failures} failures")
        return 1

    log.info(f"✅ Backup complete → {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
