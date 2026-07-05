"""Load product metadata and merge it with the reviews stream.

The metadata file (`meta_Electronics.jsonl.gz`) is ~111 MB compressed and
roughly ~1 GB uncompressed. It's small enough that we can stream it into
memory if we filter aggressively — we only keep PHONE and LAPTOP rows,
which cut the keep-rate by ~95% on Amazon's Electronics category.

The output of `build_metadata_index()` is a `dict[parent_asin → MetaRecord]`
that we then map across the review DataFrame to add `device_type`, `price`,
etc. to each review.
"""
from __future__ import annotations

import gzip
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Keyword sets for device classification.
# Order: PHONE > LAPTOP > OTHER. If a product matches both buckets, we resolve
# the tie by counting matches and falling back to PHONE (since "iPhone case"
# would otherwise leak into the laptop set on words like "pro").
# Lowercased for case-insensitive matching.
# ---------------------------------------------------------------------------
PHONE_KEYWORDS = {
    "smartphone", "iphone", "android phone", "cell phone", "cellphone",
    "mobile phone", "galaxy s", "galaxy note", "galaxy a", "galaxy z",
    "pixel phone", "google pixel", "oneplus", "xiaomi phone", "redmi",
    "huawei phone", "nokia phone", "moto g", "moto e", "moto edge",
    "unlocked phone", "5g phone", "4g phone",
    # Bare " phone" — boundary-checked to avoid "headphone" etc.
    "phone",
}
PHONE_EXCLUDE = {
    "headphone", "earphone", "microphone", "telephone", "phone case",
    "phone holder", "phone stand", "phone mount", "phone charger",
    "phone cable", "phone screen protector", "phone grip",
}

LAPTOP_KEYWORDS = {
    "laptop", "notebook computer", "macbook", "chromebook", "ultrabook",
    "thinkpad", "ideapad", "vivobook", "zenbook", "rog laptop",
    "gaming laptop", "yoga laptop", "surface laptop",
    "elitebook", "probook", "pavilion laptop", "envy laptop", "omen laptop",
}
LAPTOP_EXCLUDE = {
    "laptop bag", "laptop stand", "laptop sleeve", "laptop case",
    "laptop cooler", "laptop charger", "laptop battery", "laptop screen",
    "laptop adapter", "notebook case", "notebook bag", "notebook stand",
}


# ---------------------------------------------------------------------------
# Metadata schema
# ---------------------------------------------------------------------------


@dataclass
class MetaRecord:
    parent_asin: str
    product_title: str
    main_category: Optional[str]
    average_rating: Optional[float]
    rating_number: Optional[int]
    price: Optional[float]
    store: Optional[str]
    categories: list
    device_type: str  # "phone" | "laptop" | "other"
    has_description: bool
    has_features: bool


def _normalise_price(raw) -> Optional[float]:
    """Metadata `price` can be float, str ("$199.99"), or None — coerce to float."""
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return float(raw) if raw > 0 else None
    if isinstance(raw, str):
        # Strip currency symbols and grouping commas: "$1,299.99" → 1299.99
        cleaned = re.sub(r"[^\d.\-]", "", raw)
        try:
            value = float(cleaned)
            return value if value > 0 else None
        except ValueError:
            return None
    return None


def _classify_device(title: str, categories) -> str:
    """Return 'phone', 'laptop', or 'other' from title + categories text.

    Strategy: lowercase everything, check exclude phrases first (so "iPhone
    case" doesn't count as a phone), then count substring hits per bucket.
    Ties resolved with phone priority (phones dominate the Electronics set
    so it's the safer default for ambiguous edge cases).
    """
    bag = " ".join(
        [title or ""] + [str(c) for c in (categories or [])]
    ).lower()

    if any(ex in bag for ex in PHONE_EXCLUDE) and any(ex in bag for ex in LAPTOP_EXCLUDE):
        return "other"

    is_phone = False
    if not any(ex in bag for ex in PHONE_EXCLUDE):
        for kw in PHONE_KEYWORDS:
            # Word-boundary check for bare "phone" to skip "headphone"/"earphone"
            if kw == "phone":
                if re.search(r"(?<![a-z])phone(?!s?[\-\w])", bag):
                    is_phone = True
                    break
            elif kw in bag:
                is_phone = True
                break

    is_laptop = False
    if not any(ex in bag for ex in LAPTOP_EXCLUDE):
        for kw in LAPTOP_KEYWORDS:
            if kw in bag:
                is_laptop = True
                break

    if is_phone and not is_laptop:
        return "phone"
    if is_laptop and not is_phone:
        return "laptop"
    if is_phone and is_laptop:
        # Ambiguous — break tie toward phone (more common in Electronics).
        return "phone"
    return "other"


def _iter_meta_records(path: Path | str) -> Iterator[dict]:
    """Stream the gzipped JSONL metadata file.

    Resilient to two real-world failure modes:
      * Malformed JSON lines       → skipped, counted.
      * Truncated gzip stream      → swallowed with a WARN. The Amazon
        Reviews 2023 dumps occasionally ship with a missing EOF marker;
        gzip.read() raises EOFError mid-iteration. We treat the records
        we already read as authoritative and stop.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    skipped = 0
    yielded = 0
    f = gzip.open(path, "rt", encoding="utf-8", errors="replace")
    try:
        while True:
            try:
                line = f.readline()
            except EOFError as e:
                logger.warning(
                    f"Truncated gzip stream after {yielded:,} records "
                    f"({e}); continuing with what we have"
                )
                break
            if not line:
                break
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
                yielded += 1
            except json.JSONDecodeError:
                skipped += 1
    finally:
        try:
            f.close()
        except EOFError:
            # Closing a truncated gzip can also raise — swallow on cleanup.
            pass
    if skipped:
        logger.warning(f"Skipped {skipped} malformed metadata lines")


def build_metadata_index(
    path: Path | str,
    keep_devices: tuple = ("phone", "laptop"),
    progress_every: int = 200_000,
) -> dict[str, MetaRecord]:
    """Stream the metadata file, keep only PHONE + LAPTOP rows by default,
    return `{parent_asin → MetaRecord}`.

    Filtering on the stream lets us drop ~95%+ of the metadata before
    materialising anything in memory.
    """
    out: dict[str, MetaRecord] = {}
    seen = 0
    kept = 0
    for raw in _iter_meta_records(path):
        seen += 1
        if seen % progress_every == 0:
            logger.info(f"  …meta scanned {seen:,}, kept {kept:,}")

        parent_asin = raw.get("parent_asin") or raw.get("asin")
        if not parent_asin:
            continue

        title = raw.get("title") or ""
        categories = raw.get("categories") or []
        device_type = _classify_device(title, categories)
        if device_type not in keep_devices:
            continue

        out[parent_asin] = MetaRecord(
            parent_asin=parent_asin,
            product_title=title[:300],  # cap to avoid runaway memory
            main_category=raw.get("main_category"),
            average_rating=raw.get("average_rating"),
            rating_number=raw.get("rating_number"),
            price=_normalise_price(raw.get("price")),
            store=raw.get("store"),
            categories=categories if isinstance(categories, list) else [],
            device_type=device_type,
            has_description=bool(raw.get("description")),
            has_features=bool(raw.get("features")),
        )
        kept += 1

    logger.info(
        f"Metadata scan complete: {seen:,} products scanned, "
        f"{kept:,} kept ({kept / max(seen, 1) * 100:.1f}%)"
    )
    return out


def merge_reviews_with_meta(
    reviews: pd.DataFrame,
    meta_index: dict[str, MetaRecord],
) -> pd.DataFrame:
    """Left-join the reviews DataFrame to the metadata index on parent_asin.

    Rows whose parent_asin is missing from the index get device_type="other"
    and NaN for the metadata-only fields. We then filter to keep only phones
    and laptops so the downstream EDA isn't diluted.
    """
    # Build a small DataFrame from the index. Using to_dict + DataFrame is the
    # fastest path for ~hundreds of thousands of meta rows.
    meta_rows = [
        {
            "parent_asin": m.parent_asin,
            "product_title": m.product_title,
            "main_category": m.main_category,
            "product_avg_rating": m.average_rating,
            "product_rating_count": m.rating_number,
            "price": m.price,
            "store": m.store,
            "device_type": m.device_type,
            "has_description": m.has_description,
            "has_features": m.has_features,
        }
        for m in meta_index.values()
    ]
    meta_df = pd.DataFrame(meta_rows)

    merged = reviews.merge(meta_df, on="parent_asin", how="left")
    # Reviews with no metadata match: device_type=NaN. We label them "other"
    # so they're tracked separately from the explicit "other" classification.
    merged["device_type"] = merged["device_type"].fillna("unknown")

    logger.info(
        f"After merge: {len(merged):,} review rows, "
        f"device_type breakdown: {merged['device_type'].value_counts().to_dict()}"
    )

    # Step 3 keeps only phones + laptops for the downstream comparison work.
    keep_mask = merged["device_type"].isin(["phone", "laptop"])
    filtered = merged.loc[keep_mask].reset_index(drop=True)
    logger.info(
        f"After phone/laptop filter: {len(filtered):,} rows "
        f"({len(filtered) / max(len(merged), 1) * 100:.1f}% retained)"
    )
    return filtered


if __name__ == "__main__":
    import logging
    import sys
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    src = sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\asser\meta_Electronics.jsonl.gz"
    idx = build_metadata_index(src)
    print(f"Built index with {len(idx):,} products")
