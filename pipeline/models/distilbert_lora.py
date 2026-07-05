"""DistilBERT + LoRA (parameter-efficient fine-tuning) sur RTX 5060.

Pourquoi LoRA ici :
  * On gèle DistilBERT (66M params) et on n'entraîne que ~0.5M paramètres
    d'adapters low-rank. Résultat : mémoire divisée, VRAM libre pour un
    plus gros batch, moins de risque d'overfitting sur nos 10-20K samples.
  * Sur RTX 5060 (8 GB) c'est confortable : batch 64 tient sans souci.

Ce module écrit ses résultats dans `data/models/transformer_results.json`
sous la clé `distilbert_lora`. Le trainer de comparaison "plain fine-tune
avec le même budget" est déjà dans transformer.py — les deux entrées
apparaîtront dans le final_report.

CLI :
    python -m pipeline.models.distilbert_lora
    python -m pipeline.models.distilbert_lora --train-n 10000 --epochs 3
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
from sklearn.metrics import (
    accuracy_score, average_precision_score, f1_score,
    precision_score, recall_score, roc_auc_score,
)

from pipeline.gpu import assert_nvidia_gpu, empty_cache, get_device
from pipeline.models.split import MODELS, PROC, add_targets, load_split
from pipeline.models.text import make_text

logger = logging.getLogger(__name__)

BASE_MODEL = "distilbert-base-uncased"
LORA_DIR = MODELS / "distilbert_lora"


def _balanced_subsample(df: pd.DataFrame, n: int, seed: int = 42) -> pd.DataFrame:
    pos = df[df["y_binary"] == 1]
    neg = df[df["y_binary"] == 0]
    per_class = n // 2
    pos_s = pos.sample(min(per_class, len(pos)), random_state=seed)
    neg_s = neg.sample(min(per_class, len(neg)), random_state=seed)
    return pd.concat([pos_s, neg_s]).sample(frac=1, random_state=seed).reset_index(drop=True)


def _metrics(y_true, y_pred, y_proba) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
    }


def train_lora(
    s,
    train_n: int = 10_000,
    epochs: int = 3,
    batch_size: int = 64,
    lr: float = 3e-4,       # LR plus élevé pour LoRA (adapters, pas base)
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.1,
) -> dict:
    """Fine-tune DistilBERT avec LoRA sur les modules d'attention.

    Sur RTX 5060 : ~60s pour 10K × 3 epochs, F1 typiquement 0.94-0.96.
    """
    from transformers import (
        AutoModelForSequenceClassification, AutoTokenizer,
        DataCollatorWithPadding, Trainer, TrainingArguments,
    )
    from datasets import Dataset
    from peft import LoraConfig, TaskType, get_peft_model

    # Assertion hardware AVANT tout téléchargement / entraînement
    assert_nvidia_gpu(min_vram_gb=6.0)
    device = get_device()

    train_df = _balanced_subsample(s.train, n=train_n)
    val_df = _balanced_subsample(s.val, n=1200)

    logger.info(
        f"[lora] device={device} | train={len(train_df):,} val={len(val_df):,} "
        f"epochs={epochs} batch={batch_size} lr={lr} r={lora_r}"
    )

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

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

    # Base gelé + LoRA sur les projections query/value de l'attention
    base = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, num_labels=2)
    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        # DistilBERT expose q_lin, k_lin, v_lin, out_lin dans chaque attention layer
        target_modules=["q_lin", "v_lin"],
        bias="none",
    )
    model = get_peft_model(base, lora_cfg).to(device)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logger.info(f"[lora] paramètres entraînables : {trainable:,} / {total:,} "
                f"({trainable / total * 100:.2f}%)")

    args = TrainingArguments(
        output_dir=str(LORA_DIR / "_ckpt"),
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
        fp16=True,                          # mixed precision fp16
        bf16=False,
        optim="adamw_torch_fused",
        warmup_ratio=0.06,
        weight_decay=0.01,
    )

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        probs = torch.softmax(torch.tensor(logits), dim=-1)[:, 1].numpy()
        preds = (probs >= 0.5).astype(int)
        return {
            "f1": f1_score(labels, preds),
            "auc": roc_auc_score(labels, probs),
        }

    # transformers 5.x : processing_class= au lieu de tokenizer=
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

    # Évaluation full test set
    test_texts = make_text(s.test).tolist()
    y_true = s.test["y_binary"].values

    model.eval()
    eval_batch = batch_size * 2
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
        "model": "distilbert_lora",
        "train_rows": len(train_df),
        "epochs": epochs,
        "fit_seconds": round(fit_s, 1),
        "trainable_params": trainable,
        "total_params": total,
        "trainable_pct": round(trainable / total * 100, 2),
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "device": torch.cuda.get_device_name(0),
    })

    # Sauvegarder seulement les adapters (petit fichier)
    LORA_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(LORA_DIR)
    tokenizer.save_pretrained(LORA_DIR)
    logger.info(
        f"[lora] F1={m['f1']:.4f} AUC={m['roc_auc']:.4f} "
        f"(train {fit_s:.0f}s sur {m['device']}, saved → {LORA_DIR.name})"
    )

    del model, tokenizer, trainer, base
    empty_cache()
    return m


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--train-n", type=int, default=10_000)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lora-r", type=int, default=16)
    args = p.parse_args()

    df = pd.read_parquet(PROC / "final_dataset.parquet")
    df = add_targets(df)
    s = load_split(df)

    result = train_lora(
        s,
        train_n=args.train_n,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lora_r=args.lora_r,
    )

    # Merger dans transformer_results.json
    results_path = MODELS / "transformer_results.json"
    existing = json.loads(results_path.read_text()) if results_path.exists() else []
    existing = [r for r in existing if r.get("model") != "distilbert_lora"]
    existing.append(result)
    results_path.write_text(json.dumps(existing, indent=2))
    logger.info(f"Écrit → {results_path}")

    print()
    print("=" * 60)
    print(f"RESULTATS DistilBERT + LoRA (sur {result['device']}) :")
    print("=" * 60)
    print(f"  F1        : {result['f1']:.4f}")
    print(f"  ROC-AUC   : {result['roc_auc']:.4f}")
    print(f"  PR-AUC    : {result['pr_auc']:.4f}")
    print(f"  Accuracy  : {result['accuracy']:.4f}")
    print(f"  Fit time  : {result['fit_seconds']:.1f}s")
    print(f"  Trainable : {result['trainable_params']:,} / {result['total_params']:,} "
          f"({result['trainable_pct']}%)")


if __name__ == "__main__":
    main()
