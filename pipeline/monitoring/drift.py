"""Drift detection — feature distribution + model performance.

Two flavours:

  data drift     PSI (Population Stability Index) on numeric features,
                 chi² on categoricals. Compares a *reference* window
                 (e.g. the training set) against a *current* window
                 (recent production data, or a holdout slice).

  performance    Re-evaluates the model on the current window and compares
                 F1 / ROC-AUC against the reference performance baseline.

Outputs a JSON report with per-feature scores + an overall verdict:
  * "stable"  — all PSI < 0.1, perf drop < 1%
  * "warn"    — some PSI in 0.1–0.25 OR perf drop 1–5%
  * "alert"   — PSI > 0.25 OR perf drop > 5%

PSI thresholds follow the standard banking-industry convention.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.metrics import f1_score, roc_auc_score

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parent.parent.parent
MODELS = REPO / "data" / "models"
PROC = REPO / "data" / "processed"
MONITORING = REPO / "data" / "monitoring"
MONITORING.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Population Stability Index for a single numeric feature.
# ---------------------------------------------------------------------------


def psi(reference: np.ndarray, current: np.ndarray, n_bins: int = 10) -> float:
    """Compute PSI between two 1-D distributions.

    Step 1: build quantile bin edges from REFERENCE only.
    Step 2: count proportion of each population in each bin.
    Step 3: sum over bins of (cur - ref) * log(cur / ref).

    Returns 0 when distributions identical, increases as they diverge.
    """
    reference = np.asarray(reference, dtype=float)
    reference = reference[~np.isnan(reference)]
    current = np.asarray(current, dtype=float)
    current = current[~np.isnan(current)]
    if len(reference) == 0 or len(current) == 0:
        return float("nan")

    # Quantile edges from reference; ensure unique so digitize doesn't blow up.
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 3:
        return 0.0  # degenerate, e.g. constant feature

    ref_hist, _ = np.histogram(reference, bins=edges)
    cur_hist, _ = np.histogram(current, bins=edges)
    ref_pct = ref_hist / max(ref_hist.sum(), 1)
    cur_pct = cur_hist / max(cur_hist.sum(), 1)

    # Replace zeros with a tiny epsilon to keep log finite.
    eps = 1e-6
    ref_pct = np.where(ref_pct == 0, eps, ref_pct)
    cur_pct = np.where(cur_pct == 0, eps, cur_pct)

    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def categorical_drift(ref: pd.Series, cur: pd.Series) -> float:
    """Chi² p-value for two categorical distributions. Lower p = more drift."""
    ref_counts = ref.value_counts()
    cur_counts = cur.value_counts()
    cats = ref_counts.index.union(cur_counts.index)
    table = np.array([
        ref_counts.reindex(cats).fillna(0).values,
        cur_counts.reindex(cats).fillna(0).values,
    ])
    # Drop columns where both rows are zero.
    table = table[:, table.sum(axis=0) > 0]
    if table.shape[1] < 2:
        return 1.0
    _, p, _, _ = chi2_contingency(table)
    return float(p)


# ---------------------------------------------------------------------------
# Verdict logic
# ---------------------------------------------------------------------------


@dataclass
class DriftThresholds:
    psi_warn: float = 0.10
    psi_alert: float = 0.25
    perf_warn: float = 0.01   # 1 percentage point F1 drop
    perf_alert: float = 0.05  # 5 percentage points


def _verdict(psi_max: float, perf_drop: float, t: DriftThresholds) -> str:
    if psi_max > t.psi_alert or perf_drop > t.perf_alert:
        return "alert"
    if psi_max > t.psi_warn or perf_drop > t.perf_warn:
        return "warn"
    return "stable"


# ---------------------------------------------------------------------------
# Main drift report
# ---------------------------------------------------------------------------


NUMERIC_TO_WATCH = [
    "log_helpful_vote", "price", "product_avg_rating",
    "review_length_words", "review_age_days", "sentiment_polarity",
]
CATEGORICAL_TO_WATCH = ["device_type", "main_category", "store"]


def report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    model_path: Optional[Path] = None,
    thresholds: Optional[DriftThresholds] = None,
) -> dict:
    """Compute the full drift report. Returns a dict and saves it to disk."""
    t = thresholds or DriftThresholds()
    psi_scores: dict[str, float] = {}
    for col in NUMERIC_TO_WATCH:
        if col in reference and col in current:
            psi_scores[col] = round(psi(reference[col].values, current[col].values), 4)

    cat_pvalues: dict[str, float] = {}
    for col in CATEGORICAL_TO_WATCH:
        if col in reference and col in current:
            cat_pvalues[col] = round(categorical_drift(reference[col], current[col]), 4)

    psi_max = max(psi_scores.values()) if psi_scores else 0.0

    # Performance drift — only if we have a model + labels.
    perf = {"reference": None, "current": None, "drop": None}
    if model_path and "y_binary" in reference and "y_binary" in current:
        from pipeline.models.predict import _model_kind  # type: ignore  # noqa
        from pipeline.models.compare import _predict_proba

        model = joblib.load(model_path)
        ref_proba = _predict_proba(model, reference)
        cur_proba = _predict_proba(model, current)
        ref_pred = (ref_proba >= 0.5).astype(int)
        cur_pred = (cur_proba >= 0.5).astype(int)

        ref_f1 = float(f1_score(reference["y_binary"].values, ref_pred))
        cur_f1 = float(f1_score(current["y_binary"].values, cur_pred))
        perf["reference"] = {
            "f1": ref_f1,
            "roc_auc": float(roc_auc_score(reference["y_binary"].values, ref_proba)),
        }
        perf["current"] = {
            "f1": cur_f1,
            "roc_auc": float(roc_auc_score(current["y_binary"].values, cur_proba)),
        }
        perf["drop"] = round(ref_f1 - cur_f1, 4)

    perf_drop = perf["drop"] or 0.0
    verdict = _verdict(psi_max, perf_drop, t)

    out = {
        "verdict": verdict,
        "n_reference": len(reference),
        "n_current": len(current),
        "psi_numeric": psi_scores,
        "psi_max": round(psi_max, 4),
        "chi2_p_categorical": cat_pvalues,
        "performance": perf,
        "thresholds": t.__dict__,
        "interpretation": {
            "stable": "no concerning shift detected; safe to ship",
            "warn": "moderate drift; investigate but no immediate retrain",
            "alert": "significant drift; queue a retrain and freeze deploys",
        }[verdict],
    }
    target = MONITORING / "drift_report.json"
    target.write_text(json.dumps(out, indent=2))
    logger.info(f"Drift verdict: {verdict.upper()}  (PSI max={psi_max:.3f}, "
                f"perf drop={perf_drop:.3f})")
    logger.info(f"Wrote {target}")
    return out


# ---------------------------------------------------------------------------
# CLI — synthesise a "current" window by date-slicing the training data so
# the report runs out of the box. In production you'd point this at a
# parquet of recent inference inputs.
# ---------------------------------------------------------------------------


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    from pipeline.models.split import add_targets, load_split

    df = pd.read_parquet(PROC / "final_dataset.parquet")
    df = add_targets(df)
    s = load_split(df)
    train_df = s.train.copy()

    # Synthesised "current" window: bottom-quartile of `review_age_days`
    # i.e. the most recent reviews. This is a real distributional slice
    # against the older training data.
    cutoff = train_df["review_age_days"].quantile(0.25)
    current_df = train_df[train_df["review_age_days"] <= cutoff].copy()
    reference_df = train_df[train_df["review_age_days"] > cutoff].copy()

    logger.info(f"Synth windows: reference n={len(reference_df):,}  "
                f"current n={len(current_df):,} (most-recent quartile)")

    model_path = MODELS / "best_model.joblib"
    if not model_path.exists():
        model_path = None

    out = report(reference_df, current_df, model_path=model_path)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
