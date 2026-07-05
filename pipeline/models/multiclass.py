"""Multi-class / ordinal 1-5 rating prediction.

Three approaches, evaluated head-to-head on the test set:

  A. multinomial — straight 5-way LR on the TF-IDF features. Treats classes
                   as nominal (ignores the natural order).
  B. ordinal     — Frank & Hall 1-vs-rest decomposition: fit K-1 binary
                   models for "is the rating > k?", then back out class
                   probabilities. Cheap, no extra deps.
  C. regression  — fit ridge regression on the continuous rating, then
                   round-and-clip to {1,2,3,4,5}.

Metrics:
  * accuracy            exact-match (harsh; many predictions are off by 1)
  * MAE                 mean absolute error in stars (the user-friendly metric)
  * QWK (Cohen κ)       quadratic-weighted kappa — the canonical ordinal
                        metric. Penalises a 1→5 mistake 16× more than a 4→5.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, cohen_kappa_score, mean_absolute_error
from sklearn.pipeline import Pipeline

from pipeline.models.split import MODELS, PROC, add_targets, load_split
from pipeline.models.text import make_text

logger = logging.getLogger(__name__)


# Targets are 1..5 rounded floats from the dataset.
RATING_VALUES = np.array([1.0, 2.0, 3.0, 4.0, 5.0])


def _make_vectorizer() -> TfidfVectorizer:
    """Re-use the same vectoriser config as the binary text model so the
    multi-class and binary models are directly comparable."""
    return TfidfVectorizer(
        lowercase=True, ngram_range=(1, 2), min_df=3, max_df=0.95,
        max_features=50_000, sublinear_tf=True, strip_accents="unicode",
    )


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "qwk": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
    }


# --- A. plain multinomial -------------------------------------------------


def fit_multinomial(X_train_txt, y_train, X_test_txt, y_test) -> dict:
    pipe = Pipeline([
        ("tfidf", _make_vectorizer()),
        ("clf", LogisticRegression(
            max_iter=2000, C=4.0, class_weight="balanced",
            solver="lbfgs", random_state=42,
        )),
    ])
    t0 = perf_counter()
    pipe.fit(X_train_txt, y_train.astype(int))
    fit_s = perf_counter() - t0
    y_pred = pipe.predict(X_test_txt)
    m = _metrics(y_test, y_pred)
    logger.info(f"[multinomial]  fit {fit_s:.1f}s  acc={m['accuracy']:.3f}  MAE={m['mae']:.3f}  QWK={m['qwk']:.3f}")
    joblib.dump(pipe, MODELS / "multiclass_multinomial.joblib")
    return {"model": "multinomial", "fit_seconds": round(fit_s, 2), **m}


# --- B. ordinal (Frank & Hall) -------------------------------------------


class OrdinalLR(ClassifierMixin, BaseEstimator):
    """Ordinal LR via K-1 binary classifiers, one per cut-point.

    For ratings {1,2,3,4,5} we fit four models:
      m_1: P(y > 1)
      m_2: P(y > 2)
      m_3: P(y > 3)
      m_4: P(y > 4)
    Then P(y = k) = P(y > k-1) - P(y > k), with edge handling.

    Cheap, no extra dependencies, and respects the ordinal structure.
    Inheriting from BaseEstimator + ClassifierMixin so sklearn 1.8's
    `check_is_fitted` tag system finds the right metadata.
    """

    def __init__(self, base_factory=None):
        self.base_factory = base_factory
        self.cut_points_: list[float] = []
        self.models_: list = []

    def fit(self, X, y: np.ndarray):
        ys = np.sort(np.unique(y))
        self.cut_points_ = list(ys[:-1])
        self.models_ = []
        for cp in self.cut_points_:
            yi = (y > cp).astype(int)
            m = self.base_factory()
            m.fit(X, yi)
            self.models_.append(m)
        return self

    def predict_proba(self, X) -> np.ndarray:
        gt = np.column_stack([m.predict_proba(X)[:, 1] for m in self.models_])
        left = np.column_stack([np.ones(gt.shape[0]), gt])
        right = np.column_stack([gt, np.zeros(gt.shape[0])])
        probs = left - right
        probs = np.clip(probs, 1e-9, None)
        probs = probs / probs.sum(axis=1, keepdims=True)
        return probs

    def predict(self, X) -> np.ndarray:
        probs = self.predict_proba(X)
        classes = np.array(self.cut_points_ + [self.cut_points_[-1] + 1.0])
        return classes[probs.argmax(axis=1)]


def _ordinal_base_factory() -> LogisticRegression:
    """Top-level factory so the OrdinalLR estimator stays pickleable for joblib."""
    return LogisticRegression(
        max_iter=2000, C=4.0, class_weight="balanced",
        solver="liblinear", random_state=42,
    )


def fit_ordinal(X_train_txt, y_train, X_test_txt, y_test) -> dict:
    pipe = Pipeline([
        ("tfidf", _make_vectorizer()),
        ("ord", OrdinalLR(base_factory=_ordinal_base_factory)),
    ])
    t0 = perf_counter()
    pipe.fit(X_train_txt, y_train.astype(float))
    fit_s = perf_counter() - t0
    y_pred = pipe.predict(X_test_txt)
    m = _metrics(y_test, y_pred)
    logger.info(f"[ordinal]      fit {fit_s:.1f}s  acc={m['accuracy']:.3f}  MAE={m['mae']:.3f}  QWK={m['qwk']:.3f}")
    joblib.dump(pipe, MODELS / "multiclass_ordinal.joblib")
    return {"model": "ordinal", "fit_seconds": round(fit_s, 2), **m}


# --- C. regression then round --------------------------------------------


def fit_regression(X_train_txt, y_train, X_test_txt, y_test) -> dict:
    pipe = Pipeline([
        ("tfidf", _make_vectorizer()),
        ("reg", Ridge(alpha=1.0, random_state=42)),
    ])
    t0 = perf_counter()
    pipe.fit(X_train_txt, y_train.astype(float))
    fit_s = perf_counter() - t0
    y_pred_raw = pipe.predict(X_test_txt)
    y_pred = np.clip(np.round(y_pred_raw), 1, 5)
    m = _metrics(y_test, y_pred)
    logger.info(f"[regression]   fit {fit_s:.1f}s  acc={m['accuracy']:.3f}  MAE={m['mae']:.3f}  QWK={m['qwk']:.3f}")
    joblib.dump(pipe, MODELS / "multiclass_regression.joblib")
    return {"model": "regression", "fit_seconds": round(fit_s, 2), **m}


# --- driver ---------------------------------------------------------------


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    df = pd.read_parquet(PROC / "final_dataset.parquet")
    df = add_targets(df)
    s = load_split(df)

    X_train = make_text(s.train); y_train = s.train["rating"].astype(int).values
    X_test  = make_text(s.test);  y_test  = s.test["rating"].astype(int).values

    results = [
        fit_multinomial(X_train, y_train, X_test, y_test),
        fit_ordinal(X_train, y_train, X_test, y_test),
        fit_regression(X_train, y_train, X_test, y_test),
    ]
    out = MODELS / "multiclass_results.json"
    out.write_text(json.dumps(results, indent=2))
    logger.info(f"Wrote {out}")

    # Pick the QWK winner — it's the canonical metric for ordinal targets.
    winner = max(results, key=lambda r: r["qwk"])
    logger.info(f"Multi-class winner: {winner['model']} (QWK={winner['qwk']:.3f})")
    print("\nLeaderboard (test set, sorted by QWK):")
    print(f"{'model':>12s}  {'acc':>5s}  {'MAE':>5s}  {'QWK':>6s}")
    for r in sorted(results, key=lambda x: -x["qwk"]):
        print(f"{r['model']:>12s}  {r['accuracy']:.3f}  {r['mae']:.3f}  {r['qwk']:.3f}")


if __name__ == "__main__":
    main()
