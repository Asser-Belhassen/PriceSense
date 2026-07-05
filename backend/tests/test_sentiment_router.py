"""Tests for the sentiment scoring endpoints. These exercise the live
joblib artifact so they require `data/models/best_model.joblib` to exist —
run `python -m pipeline.models.compare` once before running the suite."""
from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("APP_ENV", "development")

import main  # noqa: E402

pytestmark = pytest.mark.integration

REPO = Path(__file__).resolve().parent.parent.parent
BEST = REPO / "data" / "models" / "best_model.joblib"


def _skip_if_no_model():
    if not BEST.exists():
        pytest.skip("Best model artifact missing — run `python -m pipeline.models.compare`")


@pytest.fixture()
def client():
    _skip_if_no_model()
    return TestClient(main.app)


def test_score_positive(client):
    r = client.post("/api/sentiment/score", json={
        "text": "Battery lasts forever, screen is beautiful, best laptop ever!",
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["label"] == "positive"
    assert body["proba_positive"] > 0.7


def test_score_negative(client):
    r = client.post("/api/sentiment/score", json={
        "text": "Broke after two weeks. Garbage. Total waste of money.",
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["label"] == "negative"
    assert body["proba_positive"] < 0.3


def test_score_with_title(client):
    r = client.post("/api/sentiment/score", json={
        "text": "Works great, no issues.",
        "title": "Five stars",
    })
    assert r.status_code == 200
    assert r.json()["label"] == "positive"


def test_score_validates_min_length(client):
    r = client.post("/api/sentiment/score", json={"text": ""})
    assert r.status_code == 422


def test_batch(client):
    r = client.post("/api/sentiment/score/batch", json={
        "items": [
            {"text": "Love it"},
            {"text": "Terrible"},
            {"text": "Works as expected"},
        ],
    })
    assert r.status_code == 200
    body = r.json()
    assert len(body["results"]) == 3
    assert body["results"][0]["label"] == "positive"
    assert body["results"][1]["label"] == "negative"


def test_batch_size_capped(client):
    r = client.post("/api/sentiment/score/batch", json={
        "items": [{"text": "x"}] * 600
    })
    assert r.status_code == 422  # exceeds max_length=500


def test_model_info(client):
    r = client.get("/api/sentiment/model")
    assert r.status_code == 200
    body = r.json()
    assert "model_name" in body
    assert "metrics" in body
    assert body["metrics"]["f1"] > 0.5
