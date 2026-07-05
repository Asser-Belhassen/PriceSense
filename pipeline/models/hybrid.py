"""Hybrid model: tabular features (numeric + categorical) hstacked with
TF-IDF text features, fed to a single LogisticRegression head.

This tests whether the tabular metadata (price, helpful_vote, product
average rating, etc.) adds signal *on top of* what the text already captures.
If the hybrid's AUC beats the text-only model, the tabular columns are
contributing complementary information.

We use scipy's sparse hstack rather than a sklearn FeatureUnion because:
  * FeatureUnion would have to materialise dense → blows up RAM at 50K cols
  * hstack on (sparse text, sparse OHE'd tabular) stays sparse end-to-end
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack, issparse
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from pipeline.models.split import MODELS, PROC, add_targets, load_split
from pipeline.models.tabular import DEFAULT_CATEGORICAL, DEFAULT_NUMERIC, feature_columns
from pipeline.models.text import make_text
from pipeline.pipe import build_column_transformer

logger = logging.getLogger(__name__)


class HybridSentimentModel(BaseEstimator, ClassifierMixin):
    """Self-contained estimator: own preprocessor + vectoriser + classifier.

    Stored as a single joblib so production code can `joblib.load(path)`
    and call `.predict_proba(df)` without rebuilding the pipeline by hand.
    """

    def __init__(
        self,
        numeric_cols: list[str] | None = None,
        categorical_cols: list[str] | None = None,
        C: float = 4.0,
        max_features: int = 50_000,
    ):
        self.numeric_cols = numeric_cols or DEFAULT_NUMERIC
        self.categorical_cols = categorical_cols or DEFAULT_CATEGORICAL
        self.C = C
        self.max_features = max_features

    def _build_components(self):
        self.preprocessor_ = build_column_transformer(self.numeric_cols, self.categorical_cols)
        self.vectorizer_ = TfidfVectorizer(
            lowercase=True, ngram_range=(1, 2), min_df=3, max_df=0.95,
            max_features=self.max_features, sublinear_tf=True, strip_accents="unicode",
        )
        self.classifier_ = LogisticRegression(
            max_iter=2000, C=self.C, class_weight="balanced",
            solver="liblinear", random_state=42,
        )

    def _materialise_X(self, df: pd.DataFrame, fit: bool):
        tab_cols = self.numeric_cols + self.categorical_cols
        tab_df = df[tab_cols]
        text = make_text(df)

        if fit:
            X_tab = self.preprocessor_.fit_transform(tab_df)
            X_txt = self.vectorizer_.fit_transform(text)
        else:
            X_tab = self.preprocessor_.transform(tab_df)
            X_txt = self.vectorizer_.transform(text)

        if not issparse(X_tab):
            X_tab = csr_matrix(X_tab)
        return hstack([X_txt, X_tab]).tocsr()

    def fit(self, df: pd.DataFrame, y):
        self._build_components()
        X = self._materialise_X(df, fit=True)
        self.classifier_.fit(X, y)
        # Track widths separately for interpretability.
        self.n_text_features_ = X.shape[1] - self.preprocessor_.transform(df[self.numeric_cols + self.categorical_cols][:1]).shape[1]
        return self

    def predict(self, df: pd.DataFrame):
        X = self._materialise_X(df, fit=False)
        return self.classifier_.predict(X)

    def predict_proba(self, df: pd.DataFrame):
        X = self._materialise_X(df, fit=False)
        return self.classifier_.predict_proba(X)


def _eval(name, y_true, y_pred, y_proba) -> dict:
    return {
        "split": name,
        "accuracy": float((y_true == y_pred).mean()),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
    }


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    df = pd.read_parquet(PROC / "final_dataset.parquet")
    df = add_targets(df)
    s = load_split(df)

    num, cat = feature_columns()
    model = HybridSentimentModel(numeric_cols=num, categorical_cols=cat)

    t0 = perf_counter()
    model.fit(s.train, s.train["y_binary"].values)
    fit_s = perf_counter() - t0
    logger.info(f"Hybrid fit in {fit_s:.1f}s "
                f"(text dim ≈ {model.n_text_features_}, tabular dim ≈ "
                f"{model._materialise_X(s.test.head(1), fit=False).shape[1] - model.n_text_features_})")

    results = {}
    for name, split_df in (("train", s.train), ("val", s.val), ("test", s.test)):
        y = split_df["y_binary"].values
        y_proba = model.predict_proba(split_df)[:, 1]
        y_pred = (y_proba >= 0.5).astype(int)
        m = _eval(name, y, y_pred, y_proba)
        results[name] = m
        logger.info(f"[hybrid] {name:>5s}  F1 {m['f1']:.3f}  AUC {m['roc_auc']:.3f}  PR-AUC {m['pr_auc']:.3f}")

    y_test = s.test["y_binary"].values
    y_pred_test = model.predict(s.test)
    cm = confusion_matrix(y_test, y_pred_test).tolist()
    report = classification_report(y_test, y_pred_test, digits=3)

    artifact = MODELS / "hybrid_model.joblib"
    joblib.dump(model, artifact)
    logger.info(f"Saved → {artifact.name}")

    out = MODELS / "hybrid_results.json"
    out.write_text(json.dumps({
        "model": "hybrid_tfidf_tabular_lr",
        "fit_seconds": round(fit_s, 2),
        **results,
        "confusion_matrix_test": cm,
        "classification_report_test": report,
        "artifact": str(artifact.relative_to(MODELS.parent.parent)),
    }, indent=2))
    logger.info(f"Wrote {out}")

    print("\nHybrid model — test metrics:")
    for k, v in results["test"].items():
        if isinstance(v, float):
            print(f"  {k:>10s}  {v:.4f}")
        else:
            print(f"  {k:>10s}  {v}")


if __name__ == "__main__":
    main()
