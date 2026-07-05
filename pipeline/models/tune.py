"""Optuna hyperparameter search for the two strongest baselines:
  * text TF-IDF + LR  (the production candidate)
  * HistGradientBoosting on tabular  (best non-text option)

Each study runs `n_trials` short fits on the train set, scoring on the
validation set via ROC-AUC (good for imbalanced positive-class definition).
The best params are then re-fit on train and reported on the test set.

Wall-time is bounded: 30 trials × ~2s/trial ≈ 60s per study by default.
Override via env: `N_TRIALS=80 python -m pipeline.models.tune`.
"""
from __future__ import annotations

import json
import logging
import os
import warnings
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import Pipeline

from pipeline.models.split import MODELS, PROC, add_targets, load_split
from pipeline.models.tabular import _Densifier, feature_columns
from pipeline.models.text import make_text
from pipeline.pipe import build_column_transformer

logger = logging.getLogger(__name__)
# Optuna's INFO is verbose — bump it to WARNING so our own logs stay readable.
optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", category=UserWarning)

N_TRIALS = int(os.environ.get("N_TRIALS", "30"))


# --- Text model search ----------------------------------------------------


def _text_objective_factory(X_train, y_train, X_val, y_val):
    """Optuna-objective closure. Returns the negative ROC-AUC (Optuna
    minimises by default, but we use `direction="maximize"` and return AUC)."""

    def objective(trial: optuna.Trial) -> float:
        params = {
            "ngram_max": trial.suggest_int("ngram_max", 1, 3),
            "min_df": trial.suggest_int("min_df", 1, 10),
            "max_df": trial.suggest_float("max_df", 0.80, 1.00),
            "max_features": trial.suggest_categorical("max_features", [10_000, 30_000, 50_000, 100_000]),
            "sublinear_tf": trial.suggest_categorical("sublinear_tf", [True, False]),
            "C": trial.suggest_float("C", 0.1, 10.0, log=True),
            "penalty": trial.suggest_categorical("penalty", ["l2", "l1"]),
        }
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(
                lowercase=True,
                ngram_range=(1, params["ngram_max"]),
                min_df=params["min_df"],
                max_df=params["max_df"],
                max_features=params["max_features"],
                sublinear_tf=params["sublinear_tf"],
                strip_accents="unicode",
            )),
            ("clf", LogisticRegression(
                max_iter=2000, C=params["C"], penalty=params["penalty"],
                class_weight="balanced", solver="liblinear", random_state=42,
            )),
        ])
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_val)[:, 1]
        return float(roc_auc_score(y_val, proba))

    return objective


# --- HGB search -----------------------------------------------------------


def _hgb_objective_factory(X_train, y_train, X_val, y_val, num, cat):
    def objective(trial: optuna.Trial) -> float:
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_iter": trial.suggest_int("max_iter", 100, 500),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 100),
            "l2_regularization": trial.suggest_float("l2_regularization", 1e-3, 10.0, log=True),
        }
        pipe = Pipeline([
            ("pre", build_column_transformer(num, cat)),
            ("dense", _Densifier()),
            ("clf", HistGradientBoostingClassifier(
                random_state=42, early_stopping=True, validation_fraction=0.15,
                **params,
            )),
        ])
        pipe.fit(X_train[num + cat], y_train)
        proba = pipe.predict_proba(X_val[num + cat])[:, 1]
        return float(roc_auc_score(y_val, proba))

    return objective


def _refit_text(best_params: dict, X_train, y_train) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True, ngram_range=(1, best_params["ngram_max"]),
            min_df=best_params["min_df"], max_df=best_params["max_df"],
            max_features=best_params["max_features"],
            sublinear_tf=best_params["sublinear_tf"], strip_accents="unicode",
        )),
        ("clf", LogisticRegression(
            max_iter=2000, C=best_params["C"], penalty=best_params["penalty"],
            class_weight="balanced", solver="liblinear", random_state=42,
        )),
    ]).fit(X_train, y_train)


def _refit_hgb(best_params: dict, X_train, y_train, num, cat) -> Pipeline:
    return Pipeline([
        ("pre", build_column_transformer(num, cat)),
        ("dense", _Densifier()),
        ("clf", HistGradientBoostingClassifier(
            random_state=42, early_stopping=True, validation_fraction=0.15,
            **best_params,
        )),
    ]).fit(X_train[num + cat], y_train)


def _eval(pipe, X, y, X_in_full=False) -> dict:
    """Run a single test-set evaluation, handling the fact that some pipes
    take raw text and others take a DataFrame slice."""
    proba = pipe.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {
        "f1": float(f1_score(y, pred)),
        "roc_auc": float(roc_auc_score(y, proba)),
    }


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    df = pd.read_parquet(PROC / "final_dataset.parquet")
    df = add_targets(df)
    s = load_split(df)

    summary = {}

    # ---- Text TF-IDF + LR study --------------------------------------
    Xtr, ytr = make_text(s.train), s.train["y_binary"].values
    Xva, yva = make_text(s.val),   s.val["y_binary"].values
    Xte, yte = make_text(s.test),  s.test["y_binary"].values

    logger.info(f"[text] starting Optuna study (n_trials={N_TRIALS})")
    t0 = perf_counter()
    study_text = optuna.create_study(direction="maximize",
                                     sampler=optuna.samplers.TPESampler(seed=42))
    study_text.optimize(_text_objective_factory(Xtr, ytr, Xva, yva), n_trials=N_TRIALS)
    elapsed_t = perf_counter() - t0
    best_text = _refit_text(study_text.best_params, Xtr, ytr)
    test_metrics = _eval(best_text, Xte, yte)
    joblib.dump(best_text, MODELS / "text_tfidf_lr_tuned.joblib")
    summary["text_tfidf_lr_tuned"] = {
        "best_val_auc": study_text.best_value,
        "best_params": study_text.best_params,
        "test_metrics": test_metrics,
        "elapsed_seconds": round(elapsed_t, 1),
        "artifact": "data/models/text_tfidf_lr_tuned.joblib",
    }
    logger.info(f"[text] best val AUC={study_text.best_value:.4f}  "
                f"test F1={test_metrics['f1']:.4f} AUC={test_metrics['roc_auc']:.4f}  "
                f"in {elapsed_t:.0f}s")

    # ---- HGB study ---------------------------------------------------
    num, cat = feature_columns()
    Xtr_t, ytr_t = s.train, s.train["y_binary"].values
    Xva_t, yva_t = s.val,   s.val["y_binary"].values
    Xte_t, yte_t = s.test,  s.test["y_binary"].values

    logger.info(f"[hgb] starting Optuna study (n_trials={N_TRIALS})")
    t0 = perf_counter()
    study_hgb = optuna.create_study(direction="maximize",
                                    sampler=optuna.samplers.TPESampler(seed=42))
    study_hgb.optimize(_hgb_objective_factory(Xtr_t, ytr_t, Xva_t, yva_t, num, cat),
                       n_trials=N_TRIALS)
    elapsed_h = perf_counter() - t0
    best_hgb = _refit_hgb(study_hgb.best_params, Xtr_t, ytr_t, num, cat)
    test_metrics_h = _eval(best_hgb, Xte_t[num + cat], yte_t)
    joblib.dump(best_hgb, MODELS / "tabular_hgb_tuned.joblib")
    summary["hgb_tuned"] = {
        "best_val_auc": study_hgb.best_value,
        "best_params": study_hgb.best_params,
        "test_metrics": test_metrics_h,
        "elapsed_seconds": round(elapsed_h, 1),
        "artifact": "data/models/tabular_hgb_tuned.joblib",
    }
    logger.info(f"[hgb] best val AUC={study_hgb.best_value:.4f}  "
                f"test F1={test_metrics_h['f1']:.4f} AUC={test_metrics_h['roc_auc']:.4f}  "
                f"in {elapsed_h:.0f}s")

    (MODELS / "tuning_results.json").write_text(json.dumps(summary, indent=2))
    logger.info("Wrote tuning_results.json")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
