"""End-to-end pipeline: gzipped source → modelling-ready parquet.

This wires together loader → metadata merge → clean → engineer →
selection into one entry point. The streaming + JSON parts are custom
functions (because sklearn doesn't know about gzip streams), but the
column transformations are exposed as a `sklearn.pipeline.Pipeline` so
they can be re-used downstream during model training.

CLI:

    # default: 500K sampled reviews, phones+laptops
    python -m pipeline.pipe

    # bigger sample (use for the final training set)
    python -m pipeline.pipe --sample-n 2000000

    # full-file mode (slow — only run when you have the disk + RAM)
    python -m pipeline.pipe --full

Outputs:
    data/processed/final_dataset.parquet
        Modelling-ready DataFrame with the kept feature set.
    data/processed/PIPELINE_SUMMARY.md
        Human-readable summary of what's in the parquet.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline.cleaning import clean
from pipeline.features import engineer
from pipeline.loader import iter_records, sample_reviews
from pipeline.metadata import build_metadata_index, merge_reviews_with_meta

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
log = logging.getLogger("pipeline")


REPO = Path(__file__).resolve().parent.parent
PROC = REPO / "data" / "processed"
DEFAULT_REVIEWS = Path(r"C:\Users\asser\Electronics.jsonl.gz")
DEFAULT_META = Path(r"C:\Users\asser\meta_Electronics.jsonl.gz")


# ---------------------------------------------------------------------------
# sklearn ColumnTransformer — for downstream model training
# ---------------------------------------------------------------------------


def build_column_transformer(
    numeric_cols: list[str], categorical_cols: list[str]
) -> ColumnTransformer:
    """The reusable feature-encoding stage. Hand this to any sklearn estimator.

    Numerics: median-impute then z-score scale.
    Categoricals: one-hot, ignoring unseen values at predict time.
    """
    numeric_pipe = Pipeline(steps=[
        ("imp", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    cat_pipe = Pipeline(steps=[
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=10)),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", cat_pipe, categorical_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


# ---------------------------------------------------------------------------
# Streaming variant for very large runs (--full)
# ---------------------------------------------------------------------------


def stream_to_dataframe(
    reviews_path: Path,
    meta_index: dict,
    chunk_size: int = 200_000,
    max_rows: Optional[int] = None,
) -> pd.DataFrame:
    """Read reviews in chunks, merge each chunk with the metadata index,
    keep only phones+laptops, and concatenate at the end.

    Filtering on each chunk (vs the full file) keeps memory bounded — the
    final concat sees only the phone+laptop matches.
    """
    pieces: list[pd.DataFrame] = []
    buf: list[dict] = []
    total = 0
    for record in iter_records(reviews_path, max_rows=max_rows):
        buf.append(record)
        if len(buf) >= chunk_size:
            chunk = pd.DataFrame(buf); buf.clear()
            merged = merge_reviews_with_meta(chunk, meta_index)
            if len(merged):
                pieces.append(merged)
            total += chunk_size
            log.info(f"  …streamed {total:,} rows, kept {sum(len(p) for p in pieces):,}")
    if buf:
        chunk = pd.DataFrame(buf)
        merged = merge_reviews_with_meta(chunk, meta_index)
        if len(merged):
            pieces.append(merged)
    out = pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()
    log.info(f"Stream complete: {len(out):,} matched rows")
    return out


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def run(
    reviews_path: Path,
    meta_path: Path,
    sample_n: Optional[int] = 500_000,
    full: bool = False,
    output: Optional[Path] = None,
) -> pd.DataFrame:
    out_path = output or (PROC / "final_dataset.parquet")
    log.info("=" * 70)
    log.info("PIPELINE START")
    log.info(f"  reviews: {reviews_path}")
    log.info(f"  meta:    {meta_path}")
    log.info(f"  mode:    {'FULL' if full else f'sample_n={sample_n:,}'}")
    log.info(f"  output:  {out_path}")
    log.info("=" * 70)

    # 1. Build the metadata index (only phones + laptops).
    log.info("[1/5] Building metadata index")
    meta_idx = build_metadata_index(meta_path, keep_devices=("phone", "laptop"))
    log.info(f"  → {len(meta_idx):,} products")

    # 2. Load reviews — either sampled (DataFrame) or full-stream.
    log.info("[2/5] Loading reviews")
    if full:
        merged = stream_to_dataframe(reviews_path, meta_idx, max_rows=None)
    else:
        raw = sample_reviews(reviews_path, n=sample_n or 500_000)
        merged = merge_reviews_with_meta(raw, meta_idx)
    log.info(f"  → {len(merged):,} merged rows")

    # 3. Clean.
    log.info("[3/5] Cleaning")
    cleaned = clean(merged)

    # 4. Engineer.
    log.info("[4/5] Engineering features")
    featured = engineer(cleaned)

    # 5. Apply selection — keep only the columns the selector chose, plus
    #    the identifiers and target. The sklearn ColumnTransformer is *not*
    #    applied here; we hand the kept frame to the next phase so the
    #    transformer can be fitted on a train fold.
    decisions_path = PROC / "feature_decisions.json"
    if decisions_path.exists():
        decisions = json.loads(decisions_path.read_text())
        kept_num = decisions["numeric_keep"]
        kept_cat = decisions["categorical_keep"]
    else:
        # Fallback if Step 7 hasn't been run yet.
        from pipeline.selection import NUMERIC_CANDIDATES, CATEGORICAL_CANDIDATES
        kept_num, kept_cat = NUMERIC_CANDIDATES, CATEGORICAL_CANDIDATES
        log.warning("feature_decisions.json missing — keeping all candidates")

    keep_cols = (
        ["rating", "user_id", "asin", "parent_asin", "timestamp", "text", "title"]
        + kept_num + kept_cat
    )
    keep_cols = [c for c in keep_cols if c in featured.columns]
    final = featured[keep_cols].copy()
    log.info(f"[5/5] Final shape: {final.shape}, columns: {list(final.columns)}")

    final.to_parquet(out_path, index=False)
    log.info(f"Wrote {out_path} ({out_path.stat().st_size / 1024**2:.1f} MB)")

    # Summary doc.
    summary_path = PROC / "PIPELINE_SUMMARY.md"
    summary_path.write_text(_summary_md(final, out_path, kept_num, kept_cat), encoding="utf-8")
    log.info(f"Wrote {summary_path}")
    return final


def _summary_md(df: pd.DataFrame, path: Path, kept_num: list[str], kept_cat: list[str]) -> str:
    return (
        "# Pipeline Output Summary\n\n"
        f"- File: `{path.relative_to(REPO)}`\n"
        f"- Rows: **{len(df):,}**\n"
        f"- Columns: **{df.shape[1]}**\n"
        f"- On-disk size: **{path.stat().st_size / 1024**2:.1f} MB** (parquet, snappy)\n"
        f"- In-memory size: **{df.memory_usage(deep=True).sum() / 1024**2:.1f} MB**\n"
        f"\n## Columns kept for modelling\n"
        f"\n**Identifiers + target + raw text**\n"
        f"- `rating` (target, float, 1–5)\n"
        f"- `user_id`, `asin`, `parent_asin`, `timestamp`\n"
        f"- `text`, `title` (raw — for downstream NLP)\n"
        f"\n**Numeric features ({len(kept_num)})**\n"
        + "".join(f"- `{c}`\n" for c in kept_num)
        + f"\n**Categorical features ({len(kept_cat)})**\n"
        + "".join(f"- `{c}`\n" for c in kept_cat)
        + "\n## Class balance\n\n"
        f"- Rating distribution:\n```\n{df['rating'].value_counts().sort_index().to_string()}\n```\n"
        f"- `device_type`: {df['device_type'].value_counts().to_dict()}\n"
        "\n## How to load\n\n"
        "```python\n"
        "import pandas as pd\n"
        f"df = pd.read_parquet('{path.relative_to(REPO).as_posix()}')\n"
        "X = df.drop(columns=['rating', 'text', 'title', 'user_id', 'asin', 'parent_asin', 'timestamp'])\n"
        "y = df['rating']\n"
        "```\n"
        "\n## Build the sklearn preprocessor\n\n"
        "```python\n"
        "from pipeline.pipe import build_column_transformer\n"
        f"pre = build_column_transformer(numeric_cols={kept_num!r}, categorical_cols={kept_cat!r})\n"
        "X_enc = pre.fit_transform(X)\n"
        "```\n"
        "\n## Ready for modelling\n\n"
        "Next phase (NOT done here): split, fit a baseline (e.g. logistic regression "
        "for binary positive/negative, or a gradient-boosted regressor for the "
        "1–5 scale), then iterate. The raw `text` column is kept so an NLP model "
        "(TF-IDF + linear, or a small transformer) can sit alongside the tabular path.\n"
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reviews-path", type=Path, default=DEFAULT_REVIEWS)
    p.add_argument("--meta-path", type=Path, default=DEFAULT_META)
    p.add_argument("--sample-n", type=int, default=500_000)
    p.add_argument("--full", action="store_true", help="Process the entire reviews file")
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args()
    run(
        reviews_path=args.reviews_path,
        meta_path=args.meta_path,
        sample_n=args.sample_n,
        full=args.full,
        output=args.output,
    )


if __name__ == "__main__":
    main()
