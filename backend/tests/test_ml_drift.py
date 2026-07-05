"""Tests for the drift-monitoring primitives. These are unit tests — they
don't need the saved model, just numpy + scipy + the dataset's shape."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))

from pipeline.monitoring.drift import (
    DriftThresholds,
    _verdict,
    categorical_drift,
    psi,
)

pytestmark = pytest.mark.unit


def test_psi_identical_distributions_is_zero():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 5_000)
    # Compute against itself (deterministic): PSI should be ~0.
    assert psi(a, a) == pytest.approx(0.0, abs=1e-9)


def test_psi_shifted_distributions_is_large():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 5_000)
    cur = rng.normal(2, 1, 5_000)  # mean shifted by 2 sigma
    score = psi(ref, cur)
    assert score > 0.5, f"expected large PSI for big mean shift, got {score}"


def test_psi_handles_nan():
    ref = np.array([1.0, 2.0, np.nan, 3.0, 4.0])
    cur = np.array([1.5, 2.5, 3.5, np.nan, 4.5])
    # Should not raise, should not be NaN
    out = psi(ref, cur)
    assert not np.isnan(out)


def test_categorical_drift_identical_pvalue_high():
    s = pd.Series(["a", "b", "c"] * 1_000)
    p = categorical_drift(s, s)
    assert p == pytest.approx(1.0)


def test_categorical_drift_different_pvalue_low():
    a = pd.Series(["x"] * 900 + ["y"] * 100)
    b = pd.Series(["x"] * 100 + ["y"] * 900)
    p = categorical_drift(a, b)
    assert p < 1e-9


def test_verdict_stable_below_thresholds():
    t = DriftThresholds()
    assert _verdict(psi_max=0.05, perf_drop=0.005, t=t) == "stable"


def test_verdict_warn_in_middle():
    t = DriftThresholds()
    assert _verdict(psi_max=0.15, perf_drop=0.005, t=t) == "warn"
    assert _verdict(psi_max=0.05, perf_drop=0.03, t=t) == "warn"


def test_verdict_alert_above_thresholds():
    t = DriftThresholds()
    assert _verdict(psi_max=0.3, perf_drop=0.0, t=t) == "alert"
    assert _verdict(psi_max=0.05, perf_drop=0.07, t=t) == "alert"
