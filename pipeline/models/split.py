"""Train / val / test split helper.

We split once, cache the row indices to disk, and reuse them across all model
runs — this is the only way to honestly compare different model families on
the SAME held-out test set.

Targets we produce:
  y_reg      — float, the raw 1–5 rating (regression target)
  y_binary   — int, 1 if rating ≥ 4 else 0 (positive vs not-positive)
  y_polarity — int, 1 if rating ≥ 4 else 0, with neutral 3-star rows DROPPED.
               More common in sentiment work; gives a cleaner two-class signal.

Splits are stratified on `y_binary` so the rare negative class stays
proportional across train/val/test.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parent.parent.parent
PROC = REPO / "data" / "processed"
MODELS = REPO / "data" / "models"
SPLIT_PATH = MODELS / "split_indices.json"

RANDOM_STATE = 42


@dataclass
class Split:
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    df: pd.DataFrame

    @property
    def train(self) -> pd.DataFrame:
        return self.df.iloc[self.train_idx].reset_index(drop=True)

    @property
    def val(self) -> pd.DataFrame:
        return self.df.iloc[self.val_idx].reset_index(drop=True)

    @property
    def test(self) -> pd.DataFrame:
        return self.df.iloc[self.test_idx].reset_index(drop=True)


def add_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Add y_reg, y_binary to a copy of df. Returns the augmented frame."""
    out = df.copy()
    out["y_reg"] = out["rating"].astype(float)
    out["y_binary"] = (out["rating"] >= 4).astype(int)
    return out


def make_split(
    df: pd.DataFrame,
    val_size: float = 0.15,
    test_size: float = 0.15,
    cache: bool = True,
) -> Split:
    """80/10/10 ish — actually 70/15/15 by default. Stratified on y_binary."""
    if "y_binary" not in df.columns:
        df = add_targets(df)

    indices = np.arange(len(df))
    # First peel off test.
    trainval_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=df["y_binary"].values,
    )
    # Then peel val out of the remaining 85%.
    val_frac_within = val_size / (1.0 - test_size)
    train_idx, val_idx = train_test_split(
        trainval_idx,
        test_size=val_frac_within,
        random_state=RANDOM_STATE,
        stratify=df.iloc[trainval_idx]["y_binary"].values,
    )

    s = Split(train_idx=train_idx, val_idx=val_idx, test_idx=test_idx, df=df)

    if cache:
        MODELS.mkdir(parents=True, exist_ok=True)
        SPLIT_PATH.write_text(
            json.dumps(
                {
                    "train_idx": train_idx.tolist(),
                    "val_idx": val_idx.tolist(),
                    "test_idx": test_idx.tolist(),
                    "random_state": RANDOM_STATE,
                },
            )
        )
        logger.info(f"Cached split indices → {SPLIT_PATH.name}")

    logger.info(
        f"Split: train={len(train_idx):,} ({len(train_idx) / len(df) * 100:.0f}%) "
        f"val={len(val_idx):,} ({len(val_idx) / len(df) * 100:.0f}%) "
        f"test={len(test_idx):,} ({len(test_idx) / len(df) * 100:.0f}%)"
    )
    # Sanity: class balance preserved.
    for name, idx in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
        pos_rate = df.iloc[idx]["y_binary"].mean()
        logger.info(f"  {name}: positive rate = {pos_rate:.3f}")
    return s


def load_split(df: pd.DataFrame) -> Split:
    """Reload the cached split. Re-runs `add_targets` so callers always see y_*."""
    if not SPLIT_PATH.exists():
        return make_split(df)
    raw = json.loads(SPLIT_PATH.read_text())
    df = add_targets(df) if "y_binary" not in df.columns else df
    return Split(
        train_idx=np.array(raw["train_idx"]),
        val_idx=np.array(raw["val_idx"]),
        test_idx=np.array(raw["test_idx"]),
        df=df,
    )


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    df = pd.read_parquet(PROC / "final_dataset.parquet")
    s = make_split(df)
    print(f"shape: {df.shape}")
    print(f"train head:\n{s.train.head(2)}")


if __name__ == "__main__":
    main()
