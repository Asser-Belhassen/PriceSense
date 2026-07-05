"""Text-only baseline: TF-IDF (word 1-2 grams) + Logistic Regression.

The hypothesis under test is "does the review text alone predict positive
sentiment well enough?". TF-IDF + LR is the canonical baseline for this —
fast to train, easy to interpret, and competitive on short product reviews.

Inputs:
  X = "title || text" string per row (title prepended once — titles are
      short and often carry the strongest signal)
  y = y_binary (rating ≥ 4)

We then export the top positive/negative coefficients so the report can show
what the model learned.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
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
from sklearn.pipeline import Pipeline

from pipeline.models.split import MODELS, PROC, add_targets, load_split

logger = logging.getLogger(__name__)


def make_text(df: pd.DataFrame) -> pd.Series:
    """Concatenate title + text for vectorisation. Strip None/NaN safely."""
    title = df["title"].fillna("").astype(str)
    text = df["text"].fillna("").astype(str)
    return (title + " . " + text).str.strip()


def _eval(name: str, y_true, y_pred, y_proba) -> dict:
    return {
        "model": name,
        "accuracy": float((y_true == y_pred).mean()),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
    }


def top_features(pipe: Pipeline, k: int = 25) -> dict:
    """Pull the top + / − coefficient words for interpretability."""
    vec: TfidfVectorizer = pipe.named_steps["tfidf"]
    clf: LogisticRegression = pipe.named_steps["clf"]
    feature_names = np.array(vec.get_feature_names_out())
    coefs = clf.coef_[0]
    top_pos_idx = np.argsort(coefs)[-k:][::-1]
    top_neg_idx = np.argsort(coefs)[:k]
    return {
        "top_positive_words": [
            {"word": str(feature_names[i]), "coef": float(coefs[i])}
            for i in top_pos_idx
        ],
        "top_negative_words": [
            {"word": str(feature_names[i]), "coef": float(coefs[i])}
            for i in top_neg_idx
        ],
    }


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    df = pd.read_parquet(PROC / "final_dataset.parquet")
    df = add_targets(df)
    s = load_split(df)

    X_train_txt = make_text(s.train); y_train = s.train["y_binary"].values
    X_val_txt   = make_text(s.val);   y_val   = s.val["y_binary"].values
    X_test_txt  = make_text(s.test);  y_test  = s.test["y_binary"].values

    pipe = Pipeline([
        # Word 1-2 grams keeps the surface form rich without exploding dim.
        # min_df=3 removes hapaxes; max_df=0.95 drops dataset-wide stopwords.
        # max_features caps the vocab at 50K — past that returns diminish.
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            min_df=3,
            max_df=0.95,
            max_features=50_000,
            sublinear_tf=True,
            strip_accents="unicode",
        )),
        ("clf", LogisticRegression(
            max_iter=2000,
            C=4.0,
            class_weight="balanced",
            solver="liblinear",  # great for sparse, supports L1/L2
            random_state=42,
        )),
    ])

    t0 = perf_counter()
    pipe.fit(X_train_txt, y_train)
    fit_s = perf_counter() - t0
    logger.info(f"Fit complete in {fit_s:.1f}s, vocab size = {len(pipe.named_steps['tfidf'].vocabulary_)}")

    # Evaluate on each split.
    results = {}
    for name, X, y in (("train", X_train_txt, y_train),
                       ("val", X_val_txt, y_val),
                       ("test", X_test_txt, y_test)):
        y_pred = pipe.predict(X)
        y_proba = pipe.predict_proba(X)[:, 1]
        m = _eval(name, y, y_pred, y_proba)
        logger.info(f"[text] {name:>5s}  F1 {m['f1']:.3f}  AUC {m['roc_auc']:.3f}  PR-AUC {m['pr_auc']:.3f}")
        results[name] = m

    cm = confusion_matrix(y_test, pipe.predict(X_test_txt)).tolist()
    report = classification_report(y_test, pipe.predict(X_test_txt), digits=3)
    coefs = top_features(pipe, k=20)

    artifact = MODELS / "text_tfidf_lr.joblib"
    joblib.dump(pipe, artifact)
    logger.info(f"Saved → {artifact.name}")

    out = MODELS / "text_results.json"
    out.write_text(json.dumps({
        "model": "text_tfidf_lr",
        "fit_seconds": round(fit_s, 2),
        "vocab_size": len(pipe.named_steps["tfidf"].vocabulary_),
        **results,
        "confusion_matrix_test": cm,
        "classification_report_test": report,
        "interpretability": coefs,
        "artifact": str(artifact.relative_to(MODELS.parent.parent)),
    }, indent=2))
    logger.info(f"Wrote {out}")

    print("\nText model — test metrics:")
    for k, v in results["test"].items():
        print(f"  {k:>10s}  {v:.4f}" if isinstance(v, float) else f"  {k:>10s}  {v}")
    # Plain ASCII labels — Windows cmd defaults to cp1252 and chokes on Unicode minus.
    print("\nTop +ve words:", [w["word"] for w in coefs["top_positive_words"][:10]])
    print("Top -ve words:", [w["word"] for w in coefs["top_negative_words"][:10]])


if __name__ == "__main__":
    main()
