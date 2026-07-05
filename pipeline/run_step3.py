"""Step 3 driver — build the metadata index + sampled review DataFrame and
write the merged result to data/processed/ for the next phases.

This is the only step that touches the full metadata file (the review file
is sampled — 500K rows is plenty for EDA). Outputs:

  data/processed/meta_index_phone_laptop.parquet  — one row per product
  data/processed/reviews_sample_raw.parquet       — sampled reviews, pre-merge
  data/processed/reviews_sample_merged.parquet    — sampled reviews ⨝ metadata
                                                    filtered to phones+laptops
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline.loader import sample_reviews
from pipeline.metadata import build_metadata_index, merge_reviews_with_meta

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger("step3")


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    out_dir = repo_root / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)

    reviews_src = Path(r"C:\Users\asser\Electronics.jsonl.gz")
    meta_src = Path(r"C:\Users\asser\meta_Electronics.jsonl.gz")
    sample_n = 500_000  # tune up to 1M later if EDA needs more signal

    # ---- (a) Sample reviews ---------------------------------------------
    log.info(f"Sampling first {sample_n:,} review records from {reviews_src.name}")
    reviews = sample_reviews(reviews_src, n=sample_n)
    raw_path = out_dir / "reviews_sample_raw.parquet"
    # `images` is a list[dict] — parquet handles it via pyarrow's nested types.
    reviews.to_parquet(raw_path, index=False)
    log.info(f"  wrote {raw_path} ({raw_path.stat().st_size / 1024**2:.1f} MB)")

    # ---- (b) Build metadata index (phones + laptops) ---------------------
    log.info(f"Streaming metadata from {meta_src.name}")
    meta_idx = build_metadata_index(meta_src, keep_devices=("phone", "laptop"))

    # Materialise the index for later inspection.
    meta_df = pd.DataFrame([m.__dict__ for m in meta_idx.values()])
    meta_path = out_dir / "meta_index_phone_laptop.parquet"
    # `categories` is a list — cast to str for stable parquet writing.
    meta_df["categories"] = meta_df["categories"].apply(lambda v: " > ".join(str(x) for x in v))
    meta_df.to_parquet(meta_path, index=False)
    log.info(f"  wrote {meta_path} ({meta_path.stat().st_size / 1024**2:.1f} MB, {len(meta_df):,} products)")

    # Device-type composition in the metadata layer:
    log.info(f"  metadata device split: {meta_df['device_type'].value_counts().to_dict()}")

    # ---- (c) Merge + filter ---------------------------------------------
    log.info("Merging reviews ⨝ metadata + filtering to phones + laptops")
    merged = merge_reviews_with_meta(reviews, meta_idx)
    merged_path = out_dir / "reviews_sample_merged.parquet"
    merged.to_parquet(merged_path, index=False)
    log.info(f"  wrote {merged_path} ({merged_path.stat().st_size / 1024**2:.1f} MB)")

    # ---- (d) Quick post-merge summary -----------------------------------
    log.info("=" * 60)
    log.info("STEP 3 SUMMARY")
    log.info("=" * 60)
    log.info(f"Sampled reviews:          {len(reviews):,}")
    log.info(f"Metadata products kept:   {len(meta_idx):,}")
    log.info(f"Merged (phone+laptop):    {len(merged):,}")
    log.info(f"  → phones:               {(merged['device_type'] == 'phone').sum():,}")
    log.info(f"  → laptops:              {(merged['device_type'] == 'laptop').sum():,}")
    log.info(f"Avg rating (phones):      {merged.loc[merged.device_type == 'phone', 'rating'].mean():.3f}")
    log.info(f"Avg rating (laptops):     {merged.loc[merged.device_type == 'laptop', 'rating'].mean():.3f}")
    log.info(f"Reviews w/ price:         {merged['price'].notna().sum():,}")


if __name__ == "__main__":
    main()
