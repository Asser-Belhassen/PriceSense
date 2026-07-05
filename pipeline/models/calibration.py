"""Probability calibration for the winning model.

Even when a classifier has good discrimination (high AUC), the raw scores
may not be valid probabilities — a "0.9" might really mean "happens 80% of
the time". Calibration fits a small monotone mapping (sigmoid or isotonic)
on a held-out fold so the output probabilities track the true frequencies.

We compare three variants on the test set:
  * raw — the trained model's predict_proba as-is
  * sigmoid (Platt) — 1-param sigmoid mapping
  * isotonic — non-parametric monotonic regression

For each we report Brier score (lower = better) and Expected Calibration
Error (ECE, lower = better), plus a reliability diagram.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import brier_score_loss

from pipeline.models.split import MODELS, PROC, add_targets, load_split
from pipeline.models.text import make_text

logger = logging.getLogger(__name__)


def expected_calibration_error(y_true, y_proba, n_bins: int = 10) -> float:
    """Standard ECE — weighted average of |bin_accuracy - bin_confidence|.

    Lower is better. 0 = perfectly calibrated; 0.1 is "noticeably off".
    """
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_proba >= lo) & (y_proba < hi if hi < 1 else y_proba <= hi)
        if not mask.any():
            continue
        acc = y_true[mask].mean()
        conf = y_proba[mask].mean()
        ece += (mask.sum() / n) * abs(acc - conf)
    return float(ece)


def reliability_curve(y_true, y_proba, n_bins: int = 10):
    bins = np.linspace(0, 1, n_bins + 1)
    centers, accs, counts = [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_proba >= lo) & (y_proba < hi if hi < 1 else y_proba <= hi)
        if not mask.any():
            continue
        centers.append((lo + hi) / 2)
        accs.append(y_true[mask].mean())
        counts.append(mask.sum())
    return np.array(centers), np.array(accs), np.array(counts)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    df = pd.read_parquet(PROC / "final_dataset.parquet")
    df = add_targets(df)
    s = load_split(df)

    # Load the text model (winner) — calibration only really matters for the
    # production-bound classifier, and the test-set ROC-AUC is highest here.
    base_pipe = joblib.load(MODELS / "text_tfidf_lr.joblib")

    X_train = make_text(s.train); y_train = s.train["y_binary"].values
    X_val   = make_text(s.val);   y_val   = s.val["y_binary"].values
    X_test  = make_text(s.test);  y_test  = s.test["y_binary"].values

    # Sigmoid (Platt) and isotonic calibrators. In sklearn 1.8+ the way to
    # wrap a pre-fit estimator is `FrozenEstimator(...)` — the calibrator
    # then fits only its mapping on the validation set, leaving the base
    # weights intact.
    frozen = FrozenEstimator(base_pipe)
    sigmoid = CalibratedClassifierCV(frozen, method="sigmoid")
    isotonic = CalibratedClassifierCV(frozen, method="isotonic")
    sigmoid.fit(X_val, y_val)
    isotonic.fit(X_val, y_val)

    raw_proba = base_pipe.predict_proba(X_test)[:, 1]
    sig_proba = sigmoid.predict_proba(X_test)[:, 1]
    iso_proba = isotonic.predict_proba(X_test)[:, 1]

    results = {}
    for name, p in (("raw", raw_proba), ("sigmoid", sig_proba), ("isotonic", iso_proba)):
        brier = brier_score_loss(y_test, p)
        ece = expected_calibration_error(y_test, p)
        results[name] = {"brier": float(brier), "ece": float(ece)}
        logger.info(f"{name:>9s}  Brier={brier:.4f}  ECE={ece:.4f}")

    # Pick whichever lowers ECE the most without inflating Brier by >5%.
    raw_brier = results["raw"]["brier"]
    candidates = [(name, r) for name, r in results.items() if name != "raw"]
    best = min(candidates, key=lambda x: x[1]["ece"])
    chosen = best[0] if best[1]["brier"] <= raw_brier * 1.05 else "raw"
    logger.info(f"Chosen calibration method: {chosen}")

    # Save the chosen calibrated model. The text-only path is the winner,
    # so this becomes the new best_model.joblib alongside the original.
    if chosen == "sigmoid":
        joblib.dump(sigmoid, MODELS / "text_tfidf_lr_calibrated.joblib")
    elif chosen == "isotonic":
        joblib.dump(isotonic, MODELS / "text_tfidf_lr_calibrated.joblib")
    else:
        # Raw won — still copy the base under the calibrated name so the
        # caller has one consistent path.
        joblib.dump(base_pipe, MODELS / "text_tfidf_lr_calibrated.joblib")

    # Reliability diagrams (three panels).
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharey=True)
    for ax, (name, p) in zip(axes, (("raw", raw_proba), ("sigmoid", sig_proba), ("isotonic", iso_proba))):
        cx, acc, cnt = reliability_curve(y_test, p)
        ax.plot([0, 1], [0, 1], "--", color="grey", linewidth=0.7, label="perfect")
        ax.plot(cx, acc, marker="o", color="#4A90E2", label="model")
        for x, y, c in zip(cx, acc, cnt):
            ax.text(x, y + 0.03, str(c), ha="center", fontsize=7, color="grey")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xlabel("predicted probability")
        ax.set_title(f"{name}  (Brier={results[name]['brier']:.4f}, ECE={results[name]['ece']:.4f})")
        if ax is axes[0]:
            ax.set_ylabel("observed positive rate")
    fig.tight_layout()
    fig.savefig(MODELS / "calibration_reliability.png", dpi=110); plt.close(fig)

    summary = {
        "base_model": "text_tfidf_lr",
        "chosen_method": chosen,
        "results": results,
        "artifact": "data/models/text_tfidf_lr_calibrated.joblib",
    }
    (MODELS / "calibration_results.json").write_text(json.dumps(summary, indent=2))
    logger.info(f"Wrote calibration_results.json + calibration_reliability.png")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
