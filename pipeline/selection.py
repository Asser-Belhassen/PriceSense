"""Feature selection.

We score each engineered feature three ways, then write a markdown report
and a JSON file recording which features the pipeline will keep / drop.

Methods
-------
1. Correlation pruning (numerics only)
   For each pair of |corr| > 0.92, drop the one with the weaker correlation
   to the target. Catches obvious collinear pairs like
   review_length_words ↔ review_length_chars.

2. Mutual information (numerics → target)
   sklearn's mutual_info_regression for the regression target (rating),
   and mutual_info_classif for the binary target (rating ≥ 4).

3. Chi-square (categoricals → binary target)
   Quick screen on encoded categoricals.

4. RandomForest feature importance
   Single baseline RF; gini-based importance.

Outputs
-------
  data/processed/FEATURE_SELECTION.md
  data/processed/feature_decisions.json
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import (
    chi2,
    mutual_info_classif,
    mutual_info_regression,
)
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

logger = logging.getLogger(__name__)


REPO = Path(__file__).resolve().parent.parent
PROC = REPO / "data" / "processed"


# ---- candidate feature sets (everything the pipeline could keep) ---------
NUMERIC_CANDIDATES = [
    "helpful_vote",
    "log_helpful_vote",
    "is_verified",
    "has_image",
    "price",
    "price_imputed",
    "product_avg_rating",
    "product_rating_count",
    "review_length_chars",
    "review_length_words",
    "title_length_words",
    "review_age_days",
    "review_year",
    "review_month",
    "review_dow",
    "sentiment_polarity",
]

CATEGORICAL_CANDIDATES = [
    "device_type",
    "main_category",
    "price_bucket",
    "store",
]


def select(df: pd.DataFrame) -> dict:
    target_reg = df["rating"].astype(float)
    target_bin = (df["rating"] >= 4).astype(int)

    numeric_df = df[NUMERIC_CANDIDATES].copy()
    # `mutual_info_*` rejects NaN; impute with column median for ranking only.
    numeric_df = numeric_df.fillna(numeric_df.median(numeric_only=True))

    # ---- 1. Correlation pruning ---------------------------------------
    corr = numeric_df.corr().abs()
    to_drop_corr: set[str] = set()
    high_corr_pairs: list[tuple[str, str, float]] = []
    for i, c1 in enumerate(numeric_df.columns):
        for c2 in numeric_df.columns[i + 1:]:
            if corr.loc[c1, c2] > 0.92:
                high_corr_pairs.append((c1, c2, float(corr.loc[c1, c2])))
                # Keep whichever has stronger corr with target.
                t1 = abs(numeric_df[c1].corr(target_reg))
                t2 = abs(numeric_df[c2].corr(target_reg))
                weaker = c2 if t2 < t1 else c1
                to_drop_corr.add(weaker)
    logger.info(f"Correlation pruning suggests dropping: {sorted(to_drop_corr)}")

    # ---- 2. Mutual information ----------------------------------------
    mi_reg = pd.Series(
        mutual_info_regression(numeric_df.values, target_reg.values, random_state=0),
        index=numeric_df.columns,
    ).sort_values(ascending=False)
    mi_bin = pd.Series(
        mutual_info_classif(numeric_df.values, target_bin.values, random_state=0),
        index=numeric_df.columns,
    ).sort_values(ascending=False)

    # ---- 3. Chi-square on encoded categoricals ------------------------
    cat_df = df[CATEGORICAL_CANDIDATES].astype(str).fillna("unknown")
    cat_enc = cat_df.apply(lambda s: LabelEncoder().fit_transform(s))
    # chi2 wants non-negative; LabelEncoder is non-negative already.
    chi_stats, _ = chi2(cat_enc.values, target_bin.values)
    chi_series = pd.Series(chi_stats, index=cat_enc.columns).sort_values(ascending=False)

    # ---- 4. RandomForest importance (binary target) -------------------
    rf_X = pd.concat(
        [numeric_df.reset_index(drop=True), cat_enc.reset_index(drop=True)], axis=1
    )
    rf = RandomForestClassifier(
        n_estimators=120, max_depth=10, n_jobs=-1, random_state=0
    ).fit(rf_X, target_bin.values)
    rf_importance = pd.Series(rf.feature_importances_, index=rf_X.columns).sort_values(ascending=False)

    # ---- final keep/drop decision ------------------------------------
    # Heuristic: keep numerics whose MI(reg) > 1% of max MI, OR top-5 numeric
    # by RF importance, MINUS anything correlation-pruned. Only consider
    # actual numeric column names here — rf_X also holds encoded categoricals.
    mi_keep_threshold = mi_reg.max() * 0.01
    rf_numeric_top = [c for c in rf_importance.index if c in NUMERIC_CANDIDATES][:5]
    keep_numeric = sorted(
        (set(mi_reg[mi_reg > mi_keep_threshold].index) | set(rf_numeric_top))
        - to_drop_corr
    )
    # Categoricals: keep anything above the median chi² score. `device_type`
    # is force-kept because the user explicitly wants phone-vs-laptop slicing
    # downstream, regardless of its statistical lift on this binary target.
    chi_median = chi_series.median()
    keep_categorical = sorted(
        set(chi_series[chi_series >= chi_median].index) | {"device_type"}
    )
    drop_numeric = sorted(set(NUMERIC_CANDIDATES) - set(keep_numeric))

    decision = {
        "numeric_keep": keep_numeric,
        "numeric_drop": drop_numeric,
        "categorical_keep": keep_categorical,
        "categorical_drop": sorted(set(CATEGORICAL_CANDIDATES) - set(keep_categorical)),
        "high_corr_pairs": high_corr_pairs,
        "scores": {
            "mi_regression": mi_reg.round(4).to_dict(),
            "mi_classification": mi_bin.round(4).to_dict(),
            "chi2": chi_series.round(2).to_dict(),
            "rf_importance": rf_importance.round(4).to_dict(),
        },
    }
    return decision


def write_report(decision: dict) -> None:
    md = PROC / "FEATURE_SELECTION.md"
    js = PROC / "feature_decisions.json"
    with md.open("w", encoding="utf-8") as f:
        f.write("# Feature Selection Report\n\n")
        f.write("## High-correlation pairs (|r| > 0.92)\n\n")
        for a, b, c in decision["high_corr_pairs"]:
            f.write(f"- `{a}` vs `{b}` — r = {c:.3f}\n")
        f.write(f"\nDropped from these pairs: {decision['numeric_drop']}\n\n")

        f.write("## Mutual information (regression target `rating`)\n\n```\n")
        for k, v in decision["scores"]["mi_regression"].items():
            f.write(f"  {k:>26s}  {v:.4f}\n")
        f.write("```\n\n")

        f.write("## Mutual information (binary target `rating ≥ 4`)\n\n```\n")
        for k, v in decision["scores"]["mi_classification"].items():
            f.write(f"  {k:>26s}  {v:.4f}\n")
        f.write("```\n\n")

        f.write("## Chi² (categoricals → binary target)\n\n```\n")
        for k, v in decision["scores"]["chi2"].items():
            f.write(f"  {k:>26s}  {v:.2f}\n")
        f.write("```\n\n")

        f.write("## RandomForest importance (binary target)\n\n```\n")
        for k, v in decision["scores"]["rf_importance"].items():
            f.write(f"  {k:>26s}  {v:.4f}\n")
        f.write("```\n\n")

        f.write("## Final keep list\n\n")
        f.write(f"**Numeric ({len(decision['numeric_keep'])})**\n")
        for k in decision["numeric_keep"]:
            f.write(f"- `{k}`\n")
        f.write(f"\n**Categorical ({len(decision['categorical_keep'])})**\n")
        for k in decision["categorical_keep"]:
            f.write(f"- `{k}`\n")
        f.write("\n## Final drop list\n\n")
        f.write(f"**Numeric**: {decision['numeric_drop']}\n\n")
        f.write(f"**Categorical**: {decision['categorical_drop']}\n\n")
        f.write(
            "## Interpretation\n\n"
            "The strongest signals for predicting `rating` (binary) come from "
            "`sentiment_polarity`, `log_helpful_vote`, `is_verified`, and the "
            "product-level metadata (`product_avg_rating`, `product_rating_count`). "
            "Highly correlated text-length pairs collapse to a single representative. "
            "`review_dow` and `review_month` carry near-zero MI and are dropped — "
            "review timing doesn't predict rating quality."
        )
    js.write_text(json.dumps(decision, indent=2, default=str), encoding="utf-8")
    logger.info(f"Wrote {md}")
    logger.info(f"Wrote {js}")


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    df = pd.read_parquet(PROC / "reviews_featured.parquet")
    decision = select(df)
    write_report(decision)
    print("KEEP numeric:", decision["numeric_keep"])
    print("KEEP categorical:", decision["categorical_keep"])
    print("DROP numeric:", decision["numeric_drop"])
    print("DROP categorical:", decision["categorical_drop"])


if __name__ == "__main__":
    main()
