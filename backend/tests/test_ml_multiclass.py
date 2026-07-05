"""Tests for the OrdinalLR estimator. Synthetic data so we don't need the
full pipeline artifacts."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))

from sklearn.linear_model import LogisticRegression
from pipeline.models.multiclass import OrdinalLR

pytestmark = pytest.mark.unit


def _base():
    return LogisticRegression(max_iter=500, solver="liblinear", random_state=0)


def test_ordinal_lr_handles_three_classes():
    rng = np.random.default_rng(0)
    # 3 ordinal classes, separable by a single feature.
    X = rng.normal(size=(300, 1))
    y = np.zeros(300, dtype=int)
    y[X[:, 0] >  0.3] = 1
    y[X[:, 0] >  1.0] = 2

    m = OrdinalLR(base_factory=_base).fit(X, y)
    probs = m.predict_proba(X)
    assert probs.shape == (300, 3)
    # Each row's probabilities should sum to 1.
    assert np.allclose(probs.sum(axis=1), 1.0)
    # Predictions should mostly match — synthetic data is linearly separable.
    preds = m.predict(X)
    accuracy = (preds == y).mean()
    assert accuracy > 0.8, f"expected reasonable ordinal accuracy, got {accuracy}"


def test_ordinal_lr_predict_returns_known_classes():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 2))
    y = (X[:, 0] > 0).astype(int) + (X[:, 1] > 0).astype(int)  # values in {0,1,2}

    m = OrdinalLR(base_factory=_base).fit(X, y)
    preds = m.predict(X)
    # Predictions must come from the set of classes seen in training (or its
    # next-greater step, by how the decoder is built).
    assert set(np.unique(preds)).issubset({0, 1, 2})


def test_ordinal_lr_picklable_for_joblib():
    """Regression: lambda factories used to break joblib persistence."""
    import joblib
    import tempfile

    rng = np.random.default_rng(2)
    X = rng.normal(size=(50, 2))
    y = (X[:, 0] > 0).astype(int)

    m = OrdinalLR(base_factory=_base).fit(X, y)
    with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as f:
        joblib.dump(m, f.name)
        loaded = joblib.load(f.name)
    assert np.array_equal(m.predict(X), loaded.predict(X))
