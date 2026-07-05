"""Streaming reader for the Amazon Reviews 2023 .jsonl.gz files.

The Electronics file is ~6 GB compressed and roughly 25–30 GB uncompressed —
we never decompress it to disk and never load it whole into memory. The
loader streams gzip → line iterator → json.loads → dict, optionally stops
after N rows for EDA/dev work, and (in the chunked variant) accumulates rows
into pandas DataFrames sized to fit in RAM.

Typical usage:

    # Stream-sample 500K rows for EDA:
    from pipeline.loader import sample_reviews
    df = sample_reviews(Path(r"C:\\Users\\asser\\Electronics.jsonl.gz"), n=500_000)

    # Full-dataset iteration (e.g. for streaming feature engineering):
    from pipeline.loader import iter_records
    for record in iter_records(path):
        ...

    # Chunked DataFrame iteration for medium ops:
    from pipeline.loader import iter_chunks
    for chunk_df in iter_chunks(path, chunk_size=200_000, max_rows=2_000_000):
        ...
"""
from __future__ import annotations

import gzip
import json
import logging
from pathlib import Path
from typing import Iterable, Iterator, Optional

import pandas as pd

logger = logging.getLogger(__name__)


# Fields documented for Amazon Reviews 2023 review records. Defensive: any
# missing key falls back to a sensible default below in `_normalise`.
REVIEW_FIELDS = [
    "rating",
    "title",
    "text",
    "images",
    "asin",
    "parent_asin",
    "user_id",
    "timestamp",
    "verified_purchase",
    "helpful_vote",
]


def _normalise(record: dict) -> dict:
    """Project a raw review JSON to the canonical schema with safe defaults.

    Keeping this here (rather than inline at every read site) means downstream
    code can trust the schema even if the upstream file ever ships partial
    records.
    """
    return {
        "rating": float(record.get("rating", 0.0) or 0.0),
        "title": record.get("title") or "",
        "text": record.get("text") or "",
        # `images` may be missing or a list[dict]; keep as list, store length too.
        "images": record.get("images") or [],
        "asin": record.get("asin") or "",
        "parent_asin": record.get("parent_asin") or "",
        "user_id": record.get("user_id") or "",
        "timestamp": int(record.get("timestamp", 0) or 0),
        "verified_purchase": bool(record.get("verified_purchase", False)),
        "helpful_vote": int(record.get("helpful_vote", 0) or 0),
    }


def iter_records(
    path: Path | str,
    max_rows: Optional[int] = None,
    progress_every: int = 500_000,
) -> Iterator[dict]:
    """Yield dicts from a gzipped JSONL file, one per line.

    Args:
        path: location of the .jsonl.gz file
        max_rows: if set, stop after this many successfully-parsed rows
        progress_every: log a progress line every N rows
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    count = 0
    skipped = 0
    # `rt` opens in text mode so json.loads gets a str, not bytes.
    # `encoding="utf-8"` matches the file format documented for the dataset.
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as e:
                skipped += 1
                if skipped <= 5:
                    logger.warning(f"Skipping malformed line {count + skipped}: {e}")
                continue
            yield _normalise(record)
            count += 1
            if count % progress_every == 0:
                logger.info(f"  …read {count:,} records")
            if max_rows and count >= max_rows:
                logger.info(f"Reached max_rows={max_rows:,}, stopping early")
                break
    logger.info(f"Done. Parsed {count:,} records (skipped {skipped} malformed)")


def iter_chunks(
    path: Path | str,
    chunk_size: int = 200_000,
    max_rows: Optional[int] = None,
) -> Iterator[pd.DataFrame]:
    """Yield DataFrames of `chunk_size` rows at a time.

    Useful when you want pandas semantics (vectorised ops, groupby) without
    holding the whole file in memory.
    """
    batch: list[dict] = []
    for record in iter_records(path, max_rows=max_rows):
        batch.append(record)
        if len(batch) >= chunk_size:
            yield pd.DataFrame(batch)
            batch = []
    if batch:
        yield pd.DataFrame(batch)


def sample_reviews(path: Path | str, n: int = 500_000) -> pd.DataFrame:
    """Read the first `n` records into a single DataFrame.

    Not a random sample — just the head. For Amazon Reviews 2023 that's still
    representative because the file isn't pre-sorted by any field that would
    bias EDA (records are roughly in append order over time). If you need a
    true random sample for a final model, swap this for reservoir sampling.
    """
    records = list(iter_records(path, max_rows=n))
    df = pd.DataFrame(records)
    logger.info(
        f"sample_reviews → DataFrame shape={df.shape}, "
        f"memory={df.memory_usage(deep=True).sum() / 1024**2:.1f} MB"
    )
    return df


if __name__ == "__main__":
    # Quick smoke test when run directly.
    import sys
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    src = sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\asser\Electronics.jsonl.gz"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    df = sample_reviews(src, n=n)
    print(df.head(3))
    print("dtypes:", df.dtypes.to_dict())
