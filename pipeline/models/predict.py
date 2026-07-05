"""Inference helper for the trained sentiment classifier.

Loads `data/models/best_model.joblib` once, exposes:

    score(text: str, title: str = "") -> dict
        → {label: "positive" | "negative", proba_positive: float}

    score_batch(items: list[dict]) -> list[dict]
        → batched version for many reviews at once

CLI:

    python -m pipeline.models.predict "this phone is amazing, battery lasts all day"
    python -m pipeline.models.predict --file reviews.txt
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import joblib
import pandas as pd

REPO = Path(__file__).resolve().parent.parent.parent
MODELS = REPO / "data" / "models"
BEST = MODELS / "best_model.joblib"
META = MODELS / "best_model_meta.json"

# Modèles HuggingFace (répertoires plutôt que joblib) — mappés depuis
# `winner_model` dans best_model_meta.json.
HF_MODEL_DIRS = {
    "distilbert_fine_tuned": MODELS / "distilbert_finetuned",
    "distilbert_lora":       MODELS / "distilbert_lora",
}

logger = logging.getLogger(__name__)


def _is_hf_kind(kind: str) -> bool:
    return kind in HF_MODEL_DIRS


@lru_cache(maxsize=1)
def get_model():
    """Charge le modèle gagnant. Cache la première fois.

    Deux formats :
      * joblib (sklearn pipeline)   → text_tfidf_lr, hybrid, etc.
      * HuggingFace directory       → distilbert_fine_tuned, distilbert_lora
    """
    kind = _model_kind()
    if _is_hf_kind(kind):
        model_dir = HF_MODEL_DIRS[kind]
        if not model_dir.exists():
            raise FileNotFoundError(
                f"HF model directory missing: {model_dir}. "
                f"Retrain via `python -m pipeline.models.transformer` or "
                f"`python -m pipeline.models.distilbert_lora`."
            )
        # Import paresseux : évite de charger transformers/torch tant qu'on
        # sert un modèle joblib.
        from pipeline.models.hf_scorer import HFSentimentScorer
        return HFSentimentScorer(model_dir)

    # Défaut : joblib.
    if not BEST.exists():
        raise FileNotFoundError(
            f"{BEST} not found. Run `python -m pipeline.models.compare` first."
        )
    return joblib.load(BEST)


def _model_kind():
    """Inspect best_model_meta.json to figure out what input shape to feed."""
    if META.exists():
        return json.loads(META.read_text()).get("winner_model", "unknown")
    return "unknown"


def _combined_text(text: str, title: str) -> str:
    """Reproduit la fonction de concaténation utilisée à l'entraînement
    (cf. pipeline.models.text.make_text) : `title . text`."""
    t = (text or "").strip()
    tt = (title or "").strip()
    return f"{tt} . {t}" if tt else t


def _prepare_input(text: str, title: str = "") -> pd.Series | pd.DataFrame | list[str]:
    """Turn raw text into the input shape the saved model expects.

    Return type varies by model :
      * `pd.Series` pour un pipeline TF-IDF (str → sparse matrix).
      * `pd.DataFrame` pour le hybrid (colonnes tabulaires + texte).
      * `list[str]` pour DistilBERT (tokenizer HF).
    """
    kind = _model_kind()
    combined = _combined_text(text, title)

    if kind == "text_tfidf_lr":
        return pd.Series([combined])
    if kind == "hybrid_tfidf_tabular_lr":
        row = {
            "title": title, "text": text,
            "has_image": 0, "is_verified": 0, "log_helpful_vote": 0.0,
            "price": None, "product_avg_rating": None, "product_rating_count": None,
            "review_age_days": 0, "review_dow": 0, "review_length_words": len(text.split()),
            "review_month": 1, "sentiment_polarity": 0.0,
            "title_length_words": len(title.split()),
            "device_type": "unknown", "main_category": "unknown", "store": "unknown",
        }
        return pd.DataFrame([row])
    if _is_hf_kind(kind):
        return [combined]
    raise ValueError(f"Unknown winner model: {kind}")


def score(text: str, title: str = "") -> dict:
    """Score one review. Returns the probability of being positive (rating ≥ 4)
    plus a discrete label."""
    model = get_model()
    X = _prepare_input(text, title)
    proba = model.predict_proba(X)
    proba_positive = float(proba[0][1])
    return {
        "label": "positive" if proba_positive >= 0.5 else "negative",
        "proba_positive": round(proba_positive, 4),
    }


def score_batch(items: Iterable[dict]) -> list[dict]:
    """Score many reviews. Each item must have at least a `text` key.

    Batches through one preprocessor call → much faster than calling
    `score()` in a Python loop.
    """
    items = list(items)
    model = get_model()
    kind = _model_kind()

    if kind == "text_tfidf_lr":
        texts = [_combined_text(it.get("text") or "", it.get("title") or "") for it in items]
        proba = model.predict_proba(pd.Series(texts))
    elif kind == "hybrid_tfidf_tabular_lr":
        rows = []
        for it in items:
            r = dict(it)
            r.setdefault("title", "")
            r.setdefault("has_image", 0); r.setdefault("is_verified", 0)
            r.setdefault("log_helpful_vote", 0.0); r.setdefault("price", None)
            r.setdefault("product_avg_rating", None); r.setdefault("product_rating_count", None)
            r.setdefault("review_age_days", 0); r.setdefault("review_dow", 0)
            r.setdefault("review_length_words", len(r["text"].split()))
            r.setdefault("review_month", 1); r.setdefault("sentiment_polarity", 0.0)
            r.setdefault("title_length_words", len(r["title"].split()))
            r.setdefault("device_type", "unknown"); r.setdefault("main_category", "unknown")
            r.setdefault("store", "unknown")
            rows.append(r)
        proba = model.predict_proba(pd.DataFrame(rows))
    elif _is_hf_kind(kind):
        texts = [_combined_text(it.get("text") or "", it.get("title") or "") for it in items]
        proba = model.predict_proba(texts)
    else:
        raise ValueError(f"Unknown winner model: {kind}")

    return [
        {
            "label": "positive" if p[1] >= 0.5 else "negative",
            "proba_positive": round(float(p[1]), 4),
        }
        for p in proba
    ]


def _demo() -> None:
    samples = [
        {"text": "Battery lasts forever, screen is beautiful, easily worth the price."},
        {"text": "Broke after two weeks. Customer service was useless. Returning it."},
        {"text": "It works as expected.", "title": "OK product"},
        {"text": "Garbage. Do not buy. Total waste of money."},
        {"text": "Love it. Best laptop I've ever owned for the price.", "title": "Amazing"},
    ]
    out = score_batch(samples)
    print(f"\nUsing model: {_model_kind()}\n")
    for s, o in zip(samples, out):
        snippet = (s.get("text") or "")[:60].replace("\n", " ")
        print(f"  [{o['label']:>8s}  p={o['proba_positive']:.3f}]  {snippet}")


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("text", nargs="?", help="single review to score")
    p.add_argument("--title", default="", help="optional title")
    p.add_argument("--file", help="path to a file with one review per line")
    p.add_argument("--demo", action="store_true", help="run the built-in demo")
    args = p.parse_args()

    if args.demo or (not args.text and not args.file):
        _demo()
        return

    if args.file:
        with open(args.file, encoding="utf-8") as f:
            items = [{"text": line.rstrip("\n")} for line in f if line.strip()]
        out = score_batch(items)
        for it, o in zip(items, out):
            print(f"[{o['label']}\tp={o['proba_positive']:.3f}]\t{it['text'][:80]}")
        return

    result = score(args.text, title=args.title)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
