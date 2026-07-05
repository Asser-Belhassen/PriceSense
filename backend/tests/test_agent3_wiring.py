"""Tests for the Agent 3 RAGAS + Collaborative Filtering wiring.

These verify the two stubs that were live-coded into the recommender:
  * `_calculate_ragas_score` should return cosine similarity (0-100), with
    sensible fallbacks when the relevancy signal is missing.
  * `_calculate_collaborative_score` should fall back to 50 (neutral) when
    no collab context is available, and call through to the real
    CollaborativeFilter when one is present.
  * The composite weights still sum to 1.0 (locked score contract).
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from agents.agent3_recommender import SmartRecommenderAgent, smart_recommender_agent


pytestmark = pytest.mark.unit


# ----------------------------------------------------------------------------
# Score contract
# ----------------------------------------------------------------------------


def test_weights_sum_to_one_within_epsilon():
    a = smart_recommender_agent
    total = a.thompson_weight + a.financial_weight + a.ragas_weight + a.collaborative_weight
    assert abs(total - 1.0) < 1e-9, total


# ----------------------------------------------------------------------------
# RAGAS scoring
# ----------------------------------------------------------------------------


def test_ragas_uses_object_similarity_score():
    agent = SmartRecommenderAgent()
    product = SimpleNamespace(similarity_score=0.73, product_id="p1")
    assert agent._calculate_ragas_score(product, "any query") == pytest.approx(73.0)


def test_ragas_falls_back_to_dict_similarity_score():
    agent = SmartRecommenderAgent()
    product = {"product_id": "p1", "similarity_score": 0.25}
    assert agent._calculate_ragas_score(product, "any query") == pytest.approx(25.0)


def test_ragas_falls_back_to_dict_score_field():
    """Qdrant returns `score`; the tools layer copies it to `similarity_score`
    but should still work if only `score` is present."""
    agent = SmartRecommenderAgent()
    product = {"product_id": "p1", "score": 0.5}
    assert agent._calculate_ragas_score(product, "any query") == pytest.approx(50.0)


def test_ragas_returns_neutral_when_missing():
    agent = SmartRecommenderAgent()
    product = SimpleNamespace(product_id="p1")  # no similarity_score attr
    assert agent._calculate_ragas_score(product, "any query") == 50.0


def test_ragas_clips_out_of_range_values():
    agent = SmartRecommenderAgent()
    over = SimpleNamespace(similarity_score=1.5, product_id="p1")
    under = SimpleNamespace(similarity_score=-0.4, product_id="p1")
    assert agent._calculate_ragas_score(over, "q") == 100.0
    assert agent._calculate_ragas_score(under, "q") == 0.0


def test_ragas_returns_neutral_on_unparseable_value():
    agent = SmartRecommenderAgent()
    product = SimpleNamespace(similarity_score="not a number", product_id="p1")
    assert agent._calculate_ragas_score(product, "q") == 50.0


# ----------------------------------------------------------------------------
# Collaborative filtering scoring
# ----------------------------------------------------------------------------


def test_collab_returns_neutral_with_no_context():
    agent = SmartRecommenderAgent()
    product = SimpleNamespace(product_id="p1")
    assert agent._calculate_collaborative_score(product, None) == 50.0


def test_collab_returns_neutral_when_collab_module_unavailable(monkeypatch):
    agent = SmartRecommenderAgent()
    monkeypatch.setattr(agent, "_collab", None)
    product = SimpleNamespace(product_id="p1")
    ctx = {"user_vector": [0.1] * 4, "all_user_vectors": {}, "purchase_history": {}}
    assert agent._calculate_collaborative_score(product, ctx) == 50.0


def test_collab_delegates_to_filter_when_ctx_present(monkeypatch):
    agent = SmartRecommenderAgent()

    seen = {}

    class FakeFilter:
        def calculate_product_score_for_user(self, **kwargs):
            seen.update(kwargs)
            return 88.0

    agent._collab = FakeFilter()
    product = SimpleNamespace(product_id="prod-42")
    ctx = {
        "user_vector": [0.1, 0.2, 0.3],
        "all_user_vectors": {"u2": [0.0, 0.0, 0.1]},
        "purchase_history": {"u2": ["prod-42", "prod-9"]},
    }

    score = agent._calculate_collaborative_score(product, ctx)
    assert score == 88.0
    assert seen["product_id"] == "prod-42"
    assert seen["user_vector"] == ctx["user_vector"]
    assert seen["all_user_vectors"] is ctx["all_user_vectors"]
    assert seen["purchase_history"] is ctx["purchase_history"]


def test_collab_swallows_exceptions_and_returns_neutral(monkeypatch):
    agent = SmartRecommenderAgent()

    class ExplodingFilter:
        def calculate_product_score_for_user(self, **kwargs):
            raise RuntimeError("filter blew up")

    agent._collab = ExplodingFilter()
    product = SimpleNamespace(product_id="p1")
    ctx = {"user_vector": [0.1], "all_user_vectors": {"u": [0.1]}, "purchase_history": {"u": []}}

    # Should not raise — should degrade to neutral.
    assert agent._calculate_collaborative_score(product, ctx) == 50.0


# ----------------------------------------------------------------------------
# Stable point ID helper (used for user vector retrieval)
# ----------------------------------------------------------------------------


def test_stable_id_is_deterministic_and_in_range():
    a = SmartRecommenderAgent._stable_id("user-123")
    b = SmartRecommenderAgent._stable_id("user-123")
    c = SmartRecommenderAgent._stable_id("user-124")
    assert a == b
    assert a != c
    assert 0 < a < 2**63
