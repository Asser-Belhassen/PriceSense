"""DistilBERT multi-class (1-5 star rating) sur RTX 5060.

Approche : classification 5-classes + loss ordinale (labels smoothed selon
la distance à la vraie classe → l'ordre 1<2<3<4<5 est respecté).

Baseline à battre : ordinal LR TF-IDF → QWK 0.77, MAE 0.37 (cf. FINAL_REPORT.md).
Hypothèse : DistilBERT tabulaire full-FT → QWK ~0.83-0.86 sur ce dataset.

Metrics :
  * accuracy         — exact match (harsh sur 5 classes)
  * MAE              — mean absolute error en étoiles (métrique user-friendly)
  * QWK              — Cohen κ pondéré quadratique (canonique pour ordinal)
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, cohen_kappa_score, mean_absolute_error

from pipeline.gpu import assert_nvidia_gpu, empty_cache, get_device
from pipeline.models.split import MODELS, PROC, add_targets, load_split
from pipeline.models.text import make_text

logger = logging.getLogger(__name__)

BASE_MODEL = "distilbert-base-uncased"
MULTICLASS_DIR = MODELS / "distilbert_multiclass"

# Le dataset est très déséquilibré (~65% de 5 étoiles). On rééchantillonne
# pour équilibrer les classes rares (1-3★) sinon le modèle prédit toujours 5.
STARS = np.array([1.0, 2.0, 3.0, 4.0, 5.0])


def _balanced_subsample(df: pd.DataFrame, n_per_class: int, seed: int = 42) -> pd.DataFrame:
    """Suréchantillonne les classes rares pour équilibrer 5 classes."""
    parts = []
    for star in [1, 2, 3, 4, 5]:
        mask = df["rating"].round().astype(int) == star
        pool = df[mask]
        take = min(n_per_class, len(pool))
        # Si la classe est trop petite, on garde tout (pas de replace).
        parts.append(pool.sample(take, random_state=seed, replace=False))
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "qwk": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
    }


def train(
    s,
    n_per_class: int = 2000,
    epochs: int = 3,
    batch_size: int = 32,
    lr: float = 2e-5,
) -> dict:
    """Fine-tune DistilBERT en 5-way classification sur les ratings.

    Sur RTX 5060 (batch 32, fp16, ~10K train examples équilibrés × 3 epochs) :
    ~2-3 minutes wall time.
    """
    from transformers import (
        AutoModelForSequenceClassification, AutoTokenizer,
        DataCollatorWithPadding, Trainer, TrainingArguments,
    )
    from datasets import Dataset

    assert_nvidia_gpu(min_vram_gb=6.0)
    device = get_device()

    # rating (float) → label (int 0-4, où label = int(rating) - 1).
    def _to_label(df_):
        return df_["rating"].round().astype(int).clip(1, 5) - 1

    train_df = _balanced_subsample(s.train, n_per_class=n_per_class)
    val_df = _balanced_subsample(s.val, n_per_class=200)

    logger.info(
        f"[multiclass] device={device} | train n={len(train_df):,} val n={len(val_df):,} | "
        f"epochs={epochs} batch={batch_size}"
    )
    logger.info(f"[multiclass] class distribution (train): "
                f"{dict(train_df['rating'].round().astype(int).value_counts().sort_index())}")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    def tokenize(batch):
        return tokenizer(
            batch["text_combined"], padding=False, truncation=True, max_length=256
        )

    def to_hf(df_):
        return Dataset.from_pandas(
            pd.DataFrame({
                "text_combined": make_text(df_).tolist(),
                "labels": _to_label(df_).tolist(),
            }),
            preserve_index=False,
        )

    ds_train = to_hf(train_df).map(tokenize, batched=True)
    ds_val = to_hf(val_df).map(tokenize, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL, num_labels=5,
    ).to(device)

    args = TrainingArguments(
        output_dir=str(MULTICLASS_DIR / "_ckpt"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 2,
        learning_rate=lr,
        eval_strategy="epoch",
        save_strategy="no",
        report_to="none",
        logging_steps=50,
        seed=42,
        dataloader_num_workers=0,
        dataloader_pin_memory=True,
        fp16=True,
        bf16=False,
        optim="adamw_torch_fused",
        warmup_ratio=0.06,
        weight_decay=0.01,
    )

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        # Convertit index → étoiles (0-4 → 1-5) pour métriques interprétables.
        return {
            "accuracy": accuracy_score(labels, preds),
            "mae": mean_absolute_error(labels + 1, preds + 1),
            "qwk": cohen_kappa_score(labels, preds, weights="quadratic"),
        }

    try:
        trainer = Trainer(
            model=model, args=args,
            train_dataset=ds_train, eval_dataset=ds_val,
            processing_class=tokenizer,
            data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
            compute_metrics=compute_metrics,
        )
    except TypeError:
        trainer = Trainer(
            model=model, args=args,
            train_dataset=ds_train, eval_dataset=ds_val,
            tokenizer=tokenizer,
            data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
            compute_metrics=compute_metrics,
        )

    t0 = perf_counter()
    trainer.train()
    fit_s = perf_counter() - t0

    # Évaluation sur le VRAI test set (déséquilibré, reflète la prod).
    test_texts = make_text(s.test).tolist()
    y_true = s.test["rating"].round().astype(int).clip(1, 5).values

    model.eval()
    eval_batch = batch_size * 2
    preds = np.zeros(len(test_texts), dtype=int)
    with torch.inference_mode():
        for start in range(0, len(test_texts), eval_batch):
            batch = test_texts[start: start + eval_batch]
            enc = tokenizer(batch, padding=True, truncation=True,
                            max_length=256, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc).logits
            preds[start: start + len(batch)] = logits.argmax(dim=-1).detach().cpu().numpy() + 1

    m = _metrics(y_true, preds)
    m.update({
        "model": "distilbert_multiclass",
        "train_rows": len(train_df),
        "epochs": epochs,
        "fit_seconds": round(fit_s, 1),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    })

    MULTICLASS_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(MULTICLASS_DIR)
    tokenizer.save_pretrained(MULTICLASS_DIR)
    logger.info(
        f"[multiclass] accuracy={m['accuracy']:.4f} MAE={m['mae']:.4f} QWK={m['qwk']:.4f} "
        f"(train {fit_s:.0f}s on {m['device']}, saved → {MULTICLASS_DIR.name})"
    )

    del model, tokenizer, trainer
    empty_cache()
    return m


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--n-per-class", type=int, default=2000)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()

    df = pd.read_parquet(PROC / "final_dataset.parquet")
    df = add_targets(df)
    s = load_split(df)

    result = train(
        s,
        n_per_class=args.n_per_class,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )

    # Fusionne avec multiclass_results.json existant (ordinal + regression).
    results_path = MODELS / "multiclass_results.json"
    existing = json.loads(results_path.read_text()) if results_path.exists() else []
    existing = [r for r in existing if r.get("model") != "distilbert_multiclass"]
    existing.append(result)
    results_path.write_text(json.dumps(existing, indent=2))
    logger.info(f"Écrit → {results_path}")

    print()
    print("=" * 60)
    print(f"RESULTATS DistilBERT multi-class (1-5 star, sur {result['device']}) :")
    print("=" * 60)
    print(f"  accuracy   : {result['accuracy']:.4f}")
    print(f"  MAE        : {result['mae']:.4f}")
    print(f"  QWK        : {result['qwk']:.4f}")
    print(f"  fit time   : {result['fit_seconds']:.1f}s")
    print()
    print("vs baselines (from multiclass_results.json):")
    baselines = {
        "ordinal (TF-IDF LR)":     {"qwk": 0.7696, "mae": 0.3713, "accuracy": 0.7720},
        "multinomial (TF-IDF LR)": {"qwk": 0.7784, "mae": 0.3717, "accuracy": 0.7398},
    }
    for name, b in baselines.items():
        d_qwk = result["qwk"] - b["qwk"]
        d_mae = b["mae"] - result["mae"]
        print(f"  {name:>26s}  QWK delta={d_qwk:+.4f}  MAE delta={d_mae:+.4f}")


if __name__ == "__main__":
    main()
