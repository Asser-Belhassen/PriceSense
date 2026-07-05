"""Feature engineering.

Adds:
  - review_length_words / review_length_chars
  - title_length_words
  - review_age_days   (days from review timestamp → most recent date in sample)
  - review_year, review_month, review_dow
  - price_bucket      (binned, with explicit 'unknown' bin)
  - is_verified       (0/1 int — easier for sklearn than bool)
  - has_image         (1 if `images` list was non-empty in the original row)
  - log_helpful_vote  (log1p stabiliser, since helpful_vote is heavy-tailed)
  - sentiment_polarity  — OPTIONAL. Simple lexicon-based score in [-1, 1].
                          Flagged with a `feature_flags` env var; off by
                          default because computing it across 16K rows costs
                          ~5s and we don't want to slow EDA reruns.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# Manually-curated tiny polarity lexicon. Cheap, deterministic, no extra
# dependencies. Good for a "directional" sentiment feature; not a substitute
# for a real model.
_POS_WORDS = {
    "love", "loved", "great", "excellent", "amazing", "perfect", "best",
    "good", "nice", "easy", "fast", "happy", "recommend", "awesome",
    "fantastic", "smooth", "beautiful", "comfortable", "wonderful",
}
_NEG_WORDS = {
    "bad", "terrible", "awful", "broken", "broke", "stopped", "stops",
    "garbage", "waste", "return", "returning", "refund", "horrible",
    "useless", "disappointed", "disappointing", "poor", "slow", "junk",
    "defective", "scam", "wrong", "fake", "issue", "issues", "problem",
    "problems", "hate", "worst", "annoying",
}


def _polarity(text: str) -> float:
    """Score in [-1, 1] from word presence. Defensive against None / NaN."""
    if not isinstance(text, str) or not text:
        return 0.0
    toks = set(text.split())
    pos = len(toks & _POS_WORDS)
    neg = len(toks & _NEG_WORDS)
    if pos == 0 and neg == 0:
        return 0.0
    return (pos - neg) / (pos + neg)


def engineer(df: pd.DataFrame, compute_sentiment: bool | None = None) -> pd.DataFrame:
    out = df.copy()

    # ---- text length features --------------------------------------------
    out["review_length_chars"] = out["text"].fillna("").str.len().astype(int)
    out["review_length_words"] = out["text"].fillna("").str.split().map(len).astype(int)
    out["title_length_words"] = out["title"].fillna("").str.split().map(len).astype(int)

    # ---- time features ---------------------------------------------------
    # Amazon Reviews 2023 uses millisecond timestamps. We anchor `review_age_days`
    # to the max timestamp in the *sample* — not "today" — so the feature is
    # reproducible regardless of when the pipeline reruns.
    dt = pd.to_datetime(out["timestamp"], unit="ms", errors="coerce")
    anchor = dt.max()
    out["review_age_days"] = (anchor - dt).dt.days.fillna(-1).astype(int)
    out["review_year"] = dt.dt.year.fillna(-1).astype(int)
    out["review_month"] = dt.dt.month.fillna(-1).astype(int)
    out["review_dow"] = dt.dt.dayofweek.fillna(-1).astype(int)

    # ---- price bucket ----------------------------------------------------
    bins = [0, 100, 300, 600, 1000, 1500, np.inf]
    labels = ["≤100", "100-300", "300-600", "600-1000", "1000-1500", ">1500"]
    bucket = pd.cut(out["price"], bins=bins, labels=labels, include_lowest=True)
    # Promote to a categorical column with an explicit "unknown" bin so NaN
    # doesn't silently disappear in downstream groupby.
    out["price_bucket"] = bucket.cat.add_categories(["unknown"]).fillna("unknown")

    # ---- simple flags ----------------------------------------------------
    out["is_verified"] = out["verified_purchase"].astype(int)

    # `images` may be a list, numpy ndarray, or None. Detect non-empty
    # without using bool(array) (which raises on numpy arrays).
    def _has_image(value) -> int:
        if value is None:
            return 0
        try:
            return 1 if len(value) > 0 else 0
        except TypeError:
            return 0
    out["has_image"] = out["images"].map(_has_image).astype(int)

    # ---- helpful_vote transform -----------------------------------------
    out["log_helpful_vote"] = np.log1p(out["helpful_vote"]).astype(float)

    # ---- optional sentiment polarity ------------------------------------
    if compute_sentiment is None:
        compute_sentiment = os.environ.get("FEATURES_SENTIMENT", "1") == "1"
    if compute_sentiment:
        # Use the lowercased text from the cleaning stage when present.
        source = out["text_lower"] if "text_lower" in out.columns else out["text"].str.lower()
        out["sentiment_polarity"] = source.map(_polarity).astype(float)
        logger.info("Computed sentiment_polarity (lexicon-based, flagged as approximate)")

    logger.info(f"Feature engineering complete: {len(out):,} rows, "
                f"{out.shape[1]} columns "
                f"(+{out.shape[1] - df.shape[1]} new)")
    return out


def main():
    import sys
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    repo = Path(__file__).resolve().parent.parent
    src = repo / "data" / "processed" / "reviews_clean.parquet"
    dst = repo / "data" / "processed" / "reviews_featured.parquet"
    df = pd.read_parquet(src)
    feat = engineer(df)
    feat.to_parquet(dst, index=False)
    print(f"wrote {dst} ({dst.stat().st_size / 1024**2:.1f} MB)")
    print("new columns added:")
    for c in feat.columns.difference(df.columns):
        print(f"  - {c}")


if __name__ == "__main__":
    main()
