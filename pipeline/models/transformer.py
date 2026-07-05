"""DistilBERT for sentiment.

Two evaluations:

  1. zero_shot — use `distilbert-base-uncased-finetuned-sst-2-english` as-is.
                 Pre-trained on SST-2 (movie reviews) — tests whether the
                 transformer's general sentiment knowledge transfers to
                 Amazon Electronics reviews without any fine-tuning.

  2. fine_tune — small fine-tune on a balanced subsample of OUR train set
                 (3K rows, 2 epochs). CPU-only, ~3–5 min. The goal is to
                 show whether a transformer can beat our TF-IDF baseline
                 *after* adapting to the dataset. We deliberately keep the
                 sample small so the script remains feasible on the
                 same machine that runs the other models.

Both write metrics to data/models/transformer_results.json. The fine-tuned
model is saved under data/models/distilbert_finetuned/ (HF format).
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from time import perf_counter
from typing import Optional

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score, average_precision_score, f1_score,
    precision_score, recall_score, roc_auc_score,
)

from pipeline.gpu import empty_cache, get_device, supports_bf16
from pipeline.models.split import MODELS, PROC, add_targets, load_split
from pipeline.models.text import make_text

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parent.parent.parent
TRANSFORMER_DIR = REPO / "data" / "models" / "distilbert_finetuned"

# Hugging Face will use a local cache; redirect to the project so we don't
# pollute the global ~/.cache. Override by setting TRANSFORMERS_CACHE.
os.environ.setdefault("TRANSFORMERS_CACHE", str(REPO / ".hf_cache"))
os.environ.setdefault("HF_HOME", str(REPO / ".hf_cache"))
# Quieter HF logging.
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "warning")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# The two relevant model ids.
ZERO_SHOT_MODEL = "distilbert-base-uncased-finetuned-sst-2-english"
FINE_TUNE_BASE = "distilbert-base-uncased"


def _metrics(y_true, y_pred, y_proba) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
    }


# ---------------------------------------------------------------------------
# 1. Zero-shot scoring
# ---------------------------------------------------------------------------


def zero_shot(texts: list[str], batch_size: int = 64) -> np.ndarray:
    """Return P(positive) for each text using the off-the-shelf SST-2 model.

    SST-2's label2id maps NEGATIVE→0, POSITIVE→1, so we read column 1.
    Truncates inputs to 256 tokens (Amazon reviews can be very long;
    256 captures the lead which usually carries the sentiment).

    Executes on GPU when CUDA is available (via pipeline.gpu.get_device).
    Default batch_size raised to 64 — the RTX 5060 handles it comfortably
    within the 8 GB budget. On CPU the loop falls back gracefully.
    """
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = get_device()
    tokenizer = AutoTokenizer.from_pretrained(ZERO_SHOT_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(ZERO_SHOT_MODEL)
    model = model.to(device).eval()

    probs = np.zeros(len(texts), dtype=float)
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = texts[start: start + batch_size]
            enc = tokenizer(
                batch, padding=True, truncation=True, max_length=256, return_tensors="pt"
            )
            # Envoi explicite du batch sur le même device que le modèle.
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc).logits
            p = torch.softmax(logits, dim=-1)[:, 1].detach().cpu().numpy()
            probs[start: start + len(batch)] = p
            if (start // batch_size) % 10 == 0:
                logger.info(f"  zero-shot scored {start + len(batch):,} / {len(texts):,}")

    # Libérer la VRAM avant le prochain modèle (fine-tune enchaîne souvent).
    del model, tokenizer
    empty_cache()
    return probs


def run_zero_shot(s) -> dict:
    logger.info(f"[zero_shot] using {ZERO_SHOT_MODEL}")
    t0 = perf_counter()
    texts = make_text(s.test).tolist()
    y_true = s.test["y_binary"].values
    proba = zero_shot(texts)
    pred = (proba >= 0.5).astype(int)
    m = _metrics(y_true, pred, proba)
    m.update({"model": "distilbert_sst2_zero_shot", "elapsed_seconds": round(perf_counter() - t0, 1)})
    logger.info(f"[zero_shot] F1={m['f1']:.4f} AUC={m['roc_auc']:.4f} "
                f"(in {m['elapsed_seconds']:.0f}s)")
    return m


# ---------------------------------------------------------------------------
# 2. Small fine-tune
# ---------------------------------------------------------------------------


def _balanced_subsample(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Take ~n rows with roughly balanced classes. The dataset is ~80/20 so
    a stratified sample biased toward 50/50 prevents the model from learning
    to just predict 'positive' for everything."""
    pos = df[df["y_binary"] == 1]
    neg = df[df["y_binary"] == 0]
    per_class = n // 2
    pos_s = pos.sample(min(per_class, len(pos)), random_state=42)
    neg_s = neg.sample(min(per_class, len(neg)), random_state=42)
    return pd.concat([pos_s, neg_s]).sample(frac=1, random_state=42).reset_index(drop=True)


def run_fine_tune(
    s,
    train_n: int = 3000,
    epochs: int = 2,
    batch_size: int | None = None,
    lr: float = 2e-5,
) -> dict:
    """Fine-tune distilbert-base-uncased on a small balanced sample.

    Device sélectionné via `pipeline.gpu.get_device()` :
      * RTX 5060 (Blackwell) : fp16 activé, batch=32, optim=adamw_torch_fused,
        pin_memory, ~30 s pour 3K × 1 epoch.
      * CPU : bf16/fp16 désactivés, batch=8, adamw torch standard, ~5 min.
    """
    from transformers import (
        AutoModelForSequenceClassification, AutoTokenizer,
        DataCollatorWithPadding, Trainer, TrainingArguments,
    )
    from datasets import Dataset

    device = get_device()
    on_gpu = device.type == "cuda"
    # Batch size auto-selected par device si non fourni.
    if batch_size is None:
        batch_size = 32 if on_gpu else 8

    train_df = _balanced_subsample(s.train, n=train_n)
    val_df = _balanced_subsample(s.val, n=600)

    logger.info(f"[fine_tune] device={device} | train n={len(train_df):,} (balanced), "
                f"val n={len(val_df):,}, epochs={epochs}, lr={lr}, batch={batch_size}")

    tokenizer = AutoTokenizer.from_pretrained(FINE_TUNE_BASE)

    def tokenize(batch):
        return tokenizer(
            batch["text_combined"], padding=False, truncation=True, max_length=256
        )

    def to_hf(df_):
        return Dataset.from_pandas(
            pd.DataFrame({
                "text_combined": make_text(df_).tolist(),
                "labels": df_["y_binary"].astype(int).tolist(),
            }),
            preserve_index=False,
        )

    ds_train = to_hf(train_df).map(tokenize, batched=True)
    ds_val = to_hf(val_df).map(tokenize, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        FINE_TUNE_BASE, num_labels=2,
    )
    model = model.to(device)

    args = TrainingArguments(
        output_dir=str(TRANSFORMER_DIR / "_ckpt"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 2,
        learning_rate=lr,
        eval_strategy="epoch",
        save_strategy="no",
        report_to="none",
        logging_steps=50,
        seed=42,
        # Sur GPU : pin memory + fused AdamW ~2× plus rapides ; fp16 divise
        # la VRAM par 2. bf16 dispo mais fp16 plus stable sur DistilBERT.
        dataloader_num_workers=0,
        dataloader_pin_memory=on_gpu,
        fp16=on_gpu and not supports_bf16() is False,  # activer fp16 sur toute Ampere+
        bf16=False,
        optim="adamw_torch_fused" if on_gpu else "adamw_torch",
        gradient_accumulation_steps=1,
    )

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        probs = torch.softmax(torch.tensor(logits), dim=-1)[:, 1].numpy()
        preds = (probs >= 0.5).astype(int)
        return {
            "f1": f1_score(labels, preds),
            "auc": roc_auc_score(labels, probs),
        }

    # transformers 5.x: `tokenizer=` was renamed to `processing_class=` on
    # the Trainer. Fall back to the old kwarg for older installs.
    try:
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=ds_train,
            eval_dataset=ds_val,
            processing_class=tokenizer,
            data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
            compute_metrics=compute_metrics,
        )
    except TypeError:
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=ds_train,
            eval_dataset=ds_val,
            tokenizer=tokenizer,
            data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
            compute_metrics=compute_metrics,
        )

    t0 = perf_counter()
    trainer.train()
    fit_s = perf_counter() - t0

    # Test set evaluation (full test set, not just balanced sub).
    test_texts = make_text(s.test).tolist()
    y_true = s.test["y_binary"].values

    # Le Trainer garde le modèle sur son device de training — on reste dessus.
    eval_batch = batch_size * 2
    model.eval()
    probs = np.zeros(len(test_texts), dtype=float)
    with torch.inference_mode():
        for start in range(0, len(test_texts), eval_batch):
            batch = test_texts[start: start + eval_batch]
            enc = tokenizer(batch, padding=True, truncation=True,
                            max_length=256, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc).logits
            p = torch.softmax(logits, dim=-1)[:, 1].detach().cpu().numpy()
            probs[start: start + len(batch)] = p
    preds = (probs >= 0.5).astype(int)
    m = _metrics(y_true, preds, probs)
    m.update({
        "model": "distilbert_fine_tuned",
        "train_rows": len(train_df),
        "epochs": epochs,
        "fit_seconds": round(fit_s, 1),
    })

    # Save the fine-tuned model in HF format for later reload.
    TRANSFORMER_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(TRANSFORMER_DIR)
    tokenizer.save_pretrained(TRANSFORMER_DIR)
    logger.info(f"[fine_tune] F1={m['f1']:.4f} AUC={m['roc_auc']:.4f} "
                f"(trained in {fit_s:.0f}s on {device}, saved → {TRANSFORMER_DIR.name})")

    # Libérer la VRAM en fin de run — utile si un autre modèle enchaîne.
    del model, tokenizer, trainer
    empty_cache()
    return m


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    import argparse
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--skip-fine-tune", action="store_true",
                   help="zero-shot only (fastest path)")
    p.add_argument("--train-n", type=int, default=3000)
    p.add_argument("--epochs", type=int, default=2)
    args = p.parse_args()

    df = pd.read_parquet(PROC / "final_dataset.parquet")
    df = add_targets(df)
    s = load_split(df)

    results = []
    results.append(run_zero_shot(s))
    if not args.skip_fine_tune:
        try:
            results.append(run_fine_tune(s, train_n=args.train_n, epochs=args.epochs))
        except Exception as e:
            logger.error(f"Fine-tune failed: {e}")
            results.append({"model": "distilbert_fine_tuned", "error": str(e)})

    out = MODELS / "transformer_results.json"
    out.write_text(json.dumps(results, indent=2))
    logger.info(f"Wrote {out}")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
