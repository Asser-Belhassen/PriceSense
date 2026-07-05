"""HTTP surface for the trained sentiment classifier.

Routes:
  POST /api/sentiment/score        single review → {label, proba_positive}
  POST /api/sentiment/score/batch  list of reviews → list of scores
  GET  /api/sentiment/model        metadata about the loaded model

The model is lazy-loaded on first call so importing this router doesn't
require the joblib artifact to exist (matters for CI / fresh checkouts).
"""
from __future__ import annotations

import json
import logging
import sys
from functools import lru_cache
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/sentiment", tags=["Sentiment"])

# Project root → so we can import the pipeline package and find the model.
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

MODELS_DIR = REPO_ROOT / "data" / "models"


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------


class ScoreRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=10_000)
    title: Optional[str] = Field(default="", max_length=500)


class ScoreResponse(BaseModel):
    label: str
    proba_positive: float


class BatchItem(BaseModel):
    text: str = Field(..., min_length=1, max_length=10_000)
    title: Optional[str] = ""


class BatchRequest(BaseModel):
    items: list[BatchItem] = Field(..., min_length=1, max_length=500)


class BatchResponse(BaseModel):
    results: list[ScoreResponse]


class ModelInfoResponse(BaseModel):
    model_name: str
    metrics: dict
    artifact_path: str


# ---------------------------------------------------------------------------
# Model resolution (lazy, cached)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _get_scorer():
    """Import the inference helpers from the pipeline. Lazy import so that
    `from backend.main import app` works even if pipeline deps aren't
    installed in the runtime environment (e.g. during HTTP-only tests).
    """
    try:
        from pipeline.models import predict
    except ImportError as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Sentiment pipeline not available: {e}",
        )
    if not predict.BEST.exists():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Model artifact missing: {predict.BEST.name}. "
                   "Run `python -m pipeline.models.compare` first.",
        )
    return predict


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.post("/score", response_model=ScoreResponse)
def score_one(req: ScoreRequest) -> ScoreResponse:
    """Score a single review. Returns probability + discrete label."""
    p = _get_scorer()
    result = p.score(text=req.text, title=req.title or "")
    return ScoreResponse(**result)


@router.post("/score/batch", response_model=BatchResponse)
def score_many(req: BatchRequest) -> BatchResponse:
    """Batch scoring. Vectorised through one preprocessor call."""
    p = _get_scorer()
    payload = [{"text": it.text, "title": it.title or ""} for it in req.items]
    results = p.score_batch(payload)
    return BatchResponse(results=[ScoreResponse(**r) for r in results])


@router.get("/model", response_model=ModelInfoResponse)
def model_info() -> ModelInfoResponse:
    """Metadata about the currently-loaded model. Useful for ops checks."""
    p = _get_scorer()
    meta_path = MODELS_DIR / "best_model_meta.json"
    if not meta_path.exists():
        raise HTTPException(status_code=500, detail="best_model_meta.json not written")
    meta = json.loads(meta_path.read_text())
    return ModelInfoResponse(
        model_name=meta.get("winner_model", "unknown"),
        metrics=meta.get("metrics", {}),
        artifact_path=meta.get("winner_artifact", ""),
    )
