"""Sélection GPU + garde-fous pour tout le pipeline ML.

Comportement :
  * `get_device()` retourne cuda:0 si dispo, sinon CPU.
  * Log une seule fois au premier appel (le nom du GPU + VRAM + compute cap).
  * `cuda_summary()` expose un snapshot mémoire, utile pour /api/health et
    le drift monitor.
  * `empty_cache()` à appeler entre gros modèles pour libérer la VRAM.

Ce module est le SEUL point d'entrée pour la sélection de device : n'utilise
pas `torch.device("cuda")` en dur ailleurs dans le code. Ainsi, un runtime
CPU-only (CI GitHub Actions, container prod) continue à fonctionner sans
crash.
"""
from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)

_LOGGED = False


def get_device() -> torch.device:
    """Renvoie cuda:0 si disponible, sinon cpu. Idempotent en logging."""
    if torch.cuda.is_available():
        _log_gpu_once()
        return torch.device("cuda:0")
    _log_cpu_once()
    return torch.device("cpu")


def _log_gpu_once() -> None:
    global _LOGGED
    if _LOGGED:
        return
    props = torch.cuda.get_device_properties(0)
    total_gb = props.total_memory / 1024**3
    logger.info(
        f"GPU : {props.name} | VRAM : {total_gb:.1f} GB | "
        f"compute {props.major}.{props.minor} | "
        f"CUDA runtime {torch.version.cuda} | torch {torch.__version__}"
    )
    # Ampere = 8.0/8.6, Ada = 8.9, Blackwell = 12.0
    if props.major < 8:
        logger.warning(
            f"Compute capability {props.major}.{props.minor} < 8.0 : "
            "les mixed-precision (bf16) ne seront pas dispo ; fp16 seulement."
        )
    _LOGGED = True


def _log_cpu_once() -> None:
    global _LOGGED
    if _LOGGED:
        return
    logger.warning(
        "CUDA indisponible — bascule sur CPU. "
        "DistilBERT ~1000× plus lent, CLIP embeddings ~500× plus lent."
    )
    _LOGGED = True


def cuda_summary() -> dict:
    """Snapshot mémoire GPU. Retourne {'available': False} en CPU-only."""
    if not torch.cuda.is_available():
        return {"available": False}
    props = torch.cuda.get_device_properties(0)
    allocated = torch.cuda.memory_allocated(0) / 1024**3
    reserved = torch.cuda.memory_reserved(0) / 1024**3
    total = props.total_memory / 1024**3
    return {
        "available": True,
        "device_name": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "torch_version": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "allocated_gb": round(allocated, 2),
        "reserved_gb": round(reserved, 2),
        "total_gb": round(total, 2),
        "utilisation_pct": round(reserved / total * 100, 1) if total > 0 else 0,
    }


def empty_cache() -> None:
    """Libère la VRAM. À appeler entre deux fine-tunes ou après un OOM."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def supports_bf16() -> bool:
    """bf16 disponible sur Ampere+ (compute >= 8.0). Utile pour choisir
    fp16 vs bf16 dans TrainingArguments."""
    if not torch.cuda.is_available():
        return False
    p = torch.cuda.get_device_properties(0)
    return p.major >= 8


def assert_nvidia_gpu(min_vram_gb: float = 4.0) -> None:
    """Garde-fou : refuse de lancer un training si on n'est PAS sur NVIDIA.

    Sur un laptop Windows hybride (Intel iGPU + NVIDIA dGPU), le compositor
    utilise l'Intel pour le rendu, mais PyTorch+CUDA route toujours vers
    NVIDIA. Ce check assert qu'on est bien sur le bon device avant de brûler
    une heure de calcul sur le CPU par accident (ou pire, sur un iGPU si un
    backend DirectML était utilisé par erreur).

    Raises:
        RuntimeError si CUDA indispo, GPU non-NVIDIA, ou VRAM trop faible.
    """
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA indisponible : PyTorch tourne sur CPU. "
            "Vérifier que torch est bien installé depuis l'index cu128 "
            "(pas la wheel CPU-only) et que le driver NVIDIA est chargé."
        )
    props = torch.cuda.get_device_properties(0)
    name = props.name.lower()
    if "nvidia" not in name and "geforce" not in name and "quadro" not in name and "tesla" not in name:
        raise RuntimeError(
            f"GPU actif = {props.name!r} — pas un NVIDIA. "
            "PyTorch a chargé un backend non-CUDA (DirectML ? oneAPI ?). "
            "Vérifier `torch.version.cuda` et l'install torch."
        )
    total_gb = props.total_memory / 1024**3
    if total_gb < min_vram_gb:
        raise RuntimeError(
            f"VRAM insuffisante : {total_gb:.1f} GB < {min_vram_gb} GB requis."
        )
    logger.info(
        f"GPU assertion OK : {props.name} | {total_gb:.1f} GB VRAM | compute {props.major}.{props.minor}"
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    dev = get_device()
    print(f"device: {dev}")
    print(f"summary: {cuda_summary()}")
    print(f"bf16 supported: {supports_bf16()}")
