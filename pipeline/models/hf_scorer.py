"""Wrapper HuggingFace pour servir DistilBERT via l'endpoint /api/sentiment.

Deux formats supportés :
  * Modèle complet fine-tuné    → `data/models/distilbert_finetuned/`
  * LoRA adapters (petit)       → `data/models/distilbert_lora/`   (~4 MB)

L'API mime celle d'un pipeline sklearn (`.predict_proba(texts)`) pour rester
drop-in avec l'inférence existante.

Chargement :
  * GPU auto-détecté (cuda:0 si dispo, sinon CPU).
  * fp16 via `torch.autocast` sur GPU — 2× throughput.
  * LRU-cache géré par le module appelant (`pipeline.models.predict`).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

logger = logging.getLogger(__name__)


class HFSentimentScorer:
    """Prédicteur binaire (positif / négatif) autour d'un DistilBERT HF.

    Utilisation :
        scorer = HFSentimentScorer(Path("data/models/distilbert_finetuned"))
        proba = scorer.predict_proba(["great phone", "waste of money"])
        # → array([[0.01, 0.99], [0.98, 0.02]])
    """

    def __init__(self, model_dir: Path, is_lora: bool | None = None):
        model_dir = Path(model_dir)
        if not model_dir.exists():
            raise FileNotFoundError(model_dir)
        self.model_dir = model_dir

        # Détection LoRA — présence d'un adapter_config.json indique un adapter
        # PEFT plutôt qu'un modèle full-FT.
        if is_lora is None:
            is_lora = (model_dir / "adapter_config.json").exists()
        self.is_lora = is_lora

        # Device — cuda:0 avec assert NVIDIA (cf. pipeline/gpu.py).
        self.device = self._select_device()
        # fp16 via autocast, pas via model.half() (LayerNorm plante en half).
        self._use_autocast = self.device.type == "cuda"

        self._load()
        logger.info(
            f"HFSentimentScorer chargé : {model_dir.name} | "
            f"device={self.device} | lora={self.is_lora} | autocast={self._use_autocast}"
        )

    def _select_device(self) -> torch.device:
        if not torch.cuda.is_available():
            return torch.device("cpu")
        name = torch.cuda.get_device_name(0).lower()
        # Garde-fou : refuse un GPU non-NVIDIA (Intel iGPU par ex.)
        if not any(t in name for t in ("nvidia", "geforce", "quadro", "tesla")):
            logger.warning(f"GPU non-NVIDIA détecté ({name}) — bascule CPU")
            return torch.device("cpu")
        return torch.device("cuda:0")

    def _load(self) -> None:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if self.is_lora:
            # LoRA : charger la base + appliquer les adapters.
            from peft import PeftModel
            base_name = "distilbert-base-uncased"
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
            base = AutoModelForSequenceClassification.from_pretrained(base_name, num_labels=2)
            self.model = PeftModel.from_pretrained(base, self.model_dir)
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_dir)

        self.model = self.model.to(self.device).eval()

    def _autocast(self):
        if self._use_autocast:
            return torch.autocast(device_type="cuda", dtype=torch.float16)
        from contextlib import nullcontext
        return nullcontext()

    def predict_proba(
        self,
        texts: Iterable[str],
        batch_size: int = 64,
        max_length: int = 256,
    ) -> np.ndarray:
        """Retourne un np.ndarray (n, 2) où col 1 = P(positif)."""
        texts = list(texts)
        if not texts:
            return np.zeros((0, 2), dtype=np.float32)

        probs = np.zeros((len(texts), 2), dtype=np.float32)
        with torch.inference_mode(), self._autocast():
            for start in range(0, len(texts), batch_size):
                batch = texts[start: start + batch_size]
                enc = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
                enc = {k: v.to(self.device) for k, v in enc.items()}
                logits = self.model(**enc).logits
                p = torch.softmax(logits, dim=-1).detach().cpu().float().numpy()
                probs[start: start + len(batch)] = p
        return probs

    def predict(self, texts: Iterable[str]) -> np.ndarray:
        return (self.predict_proba(texts)[:, 1] >= 0.5).astype(int)
