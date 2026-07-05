"""Cleaning policies for the merged reviews DataFrame.

Policies (kept explicit so the next reader can challenge them):

  price
    Missing in ~18% of rows. We do NOT drop. Strategy:
      - leave NaN for now
      - downstream FE creates `price_bucket` with an explicit "unknown" bucket
      - `price_imputed_median` is added for any model that wants a numeric

  main_category, store
    Missing in <5% of rows. Fill with "unknown" string (so groupby buckets work).

  text, title
    Never NaN per the loader. Apply minimal normalisation:
      - strip whitespace
      - lowercase ONLY into `text_lower` (kept alongside raw `text` so NLP
        downstream can choose either)

  duplicates
    The EDA flagged 33 duplicates on (user_id, asin, timestamp). Same user +
    same product + same millisecond → reposting / double-submit. Drop those,
    keeping the first.

  device_type
    Anything not in {phone, laptop} was already filtered out in Step 3.
    Nothing to do here — the explicit field stays.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# Columns where we tolerate missingness vs columns that must be present.
TOLERATE_MISSING = {"price", "main_category", "store", "product_rating_count",
                    "product_avg_rating"}


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the cleaning policy. Returns a NEW DataFrame (no mutation)."""
    before = len(df)
    out = df.copy()

    # 1. Drop exact duplicate reviews ----------------------------------------
    dupe_mask = out.duplicated(subset=["user_id", "asin", "timestamp"], keep="first")
    n_dupes = int(dupe_mask.sum())
    if n_dupes:
        out = out.loc[~dupe_mask].reset_index(drop=True)
        logger.info(f"Dropped {n_dupes} duplicate reviews "
                    f"(user_id+asin+timestamp), {len(out):,} rows remain")

    # 2. Fill string nulls with explicit "unknown" so categorical ops work ---
    for col in ("main_category", "store"):
        if col in out.columns:
            n_filled = out[col].isna().sum()
            out[col] = out[col].fillna("unknown")
            if n_filled:
                logger.info(f"Filled {n_filled:,} missing `{col}` → 'unknown'")

    # 3. Text normalisation: keep raw `text`/`title`, add `text_lower` ------
    out["text_lower"] = out["text"].fillna("").str.strip().str.lower()
    out["title_lower"] = out["title"].fillna("").str.strip().str.lower()

    # 4. Coerce numeric helpful fields to consistent dtypes ----------------
    out["helpful_vote"] = out["helpful_vote"].fillna(0).astype(int)
    out["verified_purchase"] = out["verified_purchase"].astype(bool)
    out["rating"] = out["rating"].astype(float)

    # 5. Price: leave NaN, but also publish a median-imputed copy for models
    #    that don't tolerate NaN. We impute *within* device_type so a laptop's
    #    missing price doesn't get the phone median.
    if "price" in out.columns:
        med = out.groupby("device_type")["price"].transform("median")
        out["price_imputed"] = out["price"].fillna(med)
        # If a whole device_type bucket had no prices at all, fall back to global.
        global_med = out["price"].median()
        out["price_imputed"] = out["price_imputed"].fillna(global_med)

    # 6. Sanity: drop the EDA-generated scratch columns if present -----------
    out = out.drop(columns=[c for c in ("_text_len_chars", "_text_len_words",
                                        "_review_dt", "_year", "_price_bucket",
                                        "_helpful_bucket") if c in out.columns])

    logger.info(f"Cleaning complete: {before:,} → {len(out):,} rows, "
                f"{out.shape[1]} columns")
    return out


def main():
    import sys
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    repo = Path(__file__).resolve().parent.parent
    src = repo / "data" / "processed" / "reviews_sample_merged.parquet"
    dst = repo / "data" / "processed" / "reviews_clean.parquet"
    df = pd.read_parquet(src)
    cleaned = clean(df)
    cleaned.to_parquet(dst, index=False)
    print(f"wrote {dst} ({dst.stat().st_size / 1024**2:.1f} MB)")
    print(cleaned.dtypes.to_dict())


if __name__ == "__main__":
    main()
