"""Tabular baselines: Logistic Regression, Random Forest, HistGradientBoosting.

Target: y_binary = (rating ≥ 4). This is the most actionable signal — flagging
positive vs not-positive reviews. The dataset is ~80/20 imbalanced (rating ≥ 4
is the majority), so we report ROC-AUC, PR-AUC, F1, precision, recall — not
just accuracy.

The preprocessor is the same `ColumnTransformer` used by the pipeline step,
which means the saved model artifacts can be applied to new rows that flow
through the same pipeline.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from pipeline.models.split import MODELS, PROC, add_targets, load_split


class _Densifier(BaseEstimator, TransformerMixin):
    """Sparse → dense transformer. HistGradientBoosting requires dense input,
    while LogReg / RF are happy with the sparse output of OneHotEncoder.
    Plugging this step in front of HGB only avoids re-encoding."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X.toarray() if hasattr(X, "toarray") else X

# Import the preprocessor builder from the data pipeline.
from pipeline.pipe import build_column_transformer

logger = logging.getLogger(__name__)


# We hand-pick the columns we'll feed the model — these mirror the
# feature_decisions.json keep list. Pulled in here so this module is
# self-contained even if someone re-runs it without re-running step 7.
DEFAULT_NUMERIC = [
    "has_image", "is_verified", "log_helpful_vote", "price",
    "product_avg_rating", "product_rating_count", "review_age_days",
    "review_dow", "review_length_words", "review_month",
    "sentiment_polarity", "title_length_words",
]
DEFAULT_CATEGORICAL = ["device_type", "main_category", "store"]


def feature_columns() -> tuple[list[str], list[str]]:
    """Try the JSON decisions file first, fall back to module defaults."""
    p = PROC / "feature_decisions.json"
    if p.exists():
        d = json.loads(p.read_text())
        return d["numeric_keep"], d["categorical_keep"]
    return DEFAULT_NUMERIC, DEFAULT_CATEGORICAL


def _metrics(y_true, y_pred, y_proba) -> dict:
    """Suite of binary classification metrics. We deliberately track both
    accuracy and AUC + PR-AUC since 80/20 imbalance makes raw accuracy a poor
    headline metric."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
    }


def fit_and_score(
    name: str, model, pre, X_train, y_train, X_val, y_val, X_test, y_test,
    needs_dense: bool = False,
) -> dict:
    """Wraps model + preprocessor into one sklearn Pipeline so the saved
    artifact is self-contained (does its own imputation + scaling + OHE).

    `needs_dense=True` adds a sparse→dense densifier between preprocessor
    and classifier (required for HistGradientBoosting).
    """
    t0 = perf_counter()
    steps = [("pre", pre)]
    if needs_dense:
        steps.append(("dense", _Densifier()))
    steps.append(("clf", model))
    pipe = Pipeline(steps)
    pipe.fit(X_train, y_train)
    fit_s = perf_counter() - t0

    def eval_split(label: str, X, y):
        y_pred = pipe.predict(X)
        # Some classifiers expose .predict_proba; some have decision_function;
        # for HGB and LR predict_proba is fine.
        y_proba = pipe.predict_proba(X)[:, 1]
        return _metrics(y, y_pred, y_proba), y_pred, y_proba

    train_m, _, _ = eval_split("train", X_train, y_train)
    val_m, val_pred, val_proba = eval_split("val", X_val, y_val)
    test_m, test_pred, test_proba = eval_split("test", X_test, y_test)

    cm = confusion_matrix(y_test, test_pred).tolist()
    report = classification_report(y_test, test_pred, digits=3)

    logger.info(
        f"[{name}] fit {fit_s:.1f}s | "
        f"val F1 {val_m['f1']:.3f} AUC {val_m['roc_auc']:.3f} | "
        f"test F1 {test_m['f1']:.3f} AUC {test_m['roc_auc']:.3f}"
    )

    # Save the full pipeline (preprocessor + classifier) to disk.
    artifact_path = MODELS / f"tabular_{name}.joblib"
    joblib.dump(pipe, artifact_path)
    return {
        "model": name,
        "fit_seconds": round(fit_s, 2),
        "train": train_m,
        "val": val_m,
        "test": test_m,
        "confusion_matrix_test": cm,
        "classification_report_test": report,
        "artifact": str(artifact_path.relative_to(MODELS.parent.parent)),
    }


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    df = pd.read_parquet(PROC / "final_dataset.parquet")
    df = add_targets(df)
    s = load_split(df)

    numeric_cols, categorical_cols = feature_columns()
    pre = build_column_transformer(numeric_cols, categorical_cols)

    feature_cols = numeric_cols + categorical_cols
    X_train = s.train[feature_cols]; y_train = s.train["y_binary"].values
    X_val   = s.val[feature_cols];   y_val   = s.val["y_binary"].values
    X_test  = s.test[feature_cols];  y_test  = s.test["y_binary"].values

    pos_rate = y_train.mean()
    logger.info(f"Train positive rate (y_binary): {pos_rate:.3f}")

    # Class weight balancing for the linear baseline + RF.
    # HGB has its own internal handling for imbalance via sample_weight, but
    # for an apples-to-apples comparison we leave it out here.
    results = []
    results.append(fit_and_score(
        "logreg",
        LogisticRegression(max_iter=1000, class_weight="balanced", n_jobs=-1, random_state=42),
        pre, X_train, y_train, X_val, y_val, X_test, y_test,
    ))
    results.append(fit_and_score(
        "random_forest",
        RandomForestClassifier(
            n_estimators=300, max_depth=None, min_samples_leaf=2,
            n_jobs=-1, random_state=42, class_weight="balanced",
        ),
        pre, X_train, y_train, X_val, y_val, X_test, y_test,
    ))
    results.append(fit_and_score(
        "hgb",
        HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.06, max_depth=None,
            random_state=42, early_stopping=True, validation_fraction=0.15,
        ),
        pre, X_train, y_train, X_val, y_val, X_test, y_test,
        needs_dense=True,
    ))

    out = MODELS / "tabular_results.json"
    out.write_text(json.dumps(results, indent=2))
    logger.info(f"Wrote {out}")

    # Print a quick leaderboard
    print("\nLeaderboard (test set):")
    print(f"{'model':>16s}  {'F1':>6s}  {'ROC-AUC':>8s}  {'PR-AUC':>7s}  {'accuracy':>8s}")
    for r in sorted(results, key=lambda x: -x["test"]["roc_auc"]):
        m = r["test"]
        print(f"{r['model']:>16s}  {m['f1']:>6.3f}  {m['roc_auc']:>8.3f}  "
              f"{m['pr_auc']:>7.3f}  {m['accuracy']:>8.3f}")


if __name__ == "__main__":
    main()
