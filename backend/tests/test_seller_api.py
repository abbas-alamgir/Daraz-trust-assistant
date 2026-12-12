"""Seller module tests (API + predictor).  Run from the project root:

    python -m pytest backend/tests -q
"""
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.app.main import app  # noqa: E402
from backend.app.services import seller_predictor as sp  # noqa: E402

client = TestClient(app)
URL = "/api/v1/analyze/seller"

TYPICAL = {
    "name": "Typical Store", "rating": 4.4, "positive_rating_pct": 86, "product_count": 40,
    "review_count": 300, "account_age_days": 700,
    "rating_distribution": {"1": 10, "2": 5, "3": 20, "4": 60, "5": 205},
}
SUSPICIOUS_LOOKING = {
    "name": "Odd Store", "rating": 5.0, "positive_rating_pct": 100, "product_count": 3,
    "review_count": 400, "account_age_days": 40,
    "rating_distribution": {"1": 0, "2": 0, "3": 1, "4": 2, "5": 397},
}
TAGS = ("[model-derived]", "[observed]", "[data gap]")


def post(payload):
    return client.post(URL, json=payload)


# ---------------------------------------------------------------- basic
def test_health():
    r = client.get("/api/v1/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


def test_complete_input():
    r = post(TYPICAL)
    assert r.status_code == 200
    body = r.json()
    assert body["available"] is True
    assert body["data_quality_status"] == "complete"
    assert body["data_completeness"] == 1.0
    assert body["risk_level"] in {"elevated_concern", "below_threshold"}
    assert 0.0 <= body["risk_score"] <= 1.0
    assert body["missing_features"] == []


def test_score_direction_is_sensible():
    typical = post(TYPICAL).json()["risk_score"]
    odd = post(SUSPICIOUS_LOOKING).json()["risk_score"]
    assert odd > typical


def test_evidence_is_labelled_and_limitations_mention_synthetic_data():
    body = post(SUSPICIOUS_LOOKING).json()
    assert body["evidence"], "expected evidence for a flagged-looking seller"
    for e in body["evidence"]:
        assert e["description"].startswith(TAGS)
        assert e["severity"] in {"low", "medium", "high"}
    assert any("synthetic" in text.lower() for text in body["limitations"])


# ---------------------------------------------------------------- missing data
def test_partial_input_is_scored_and_gaps_are_not_treated_as_risk():
    payload = {k: v for k, v in TYPICAL.items() if k != "rating_distribution"}  # 5 of 10 features
    body = post(payload).json()
    assert body["available"] is True
    assert body["data_quality_status"] == "partial"
    assert len(body["missing_features"]) == 5
    gaps = [e for e in body["evidence"] if e["description"].startswith("[data gap]")]
    assert gaps and all(e["severity"] == "low" for e in gaps)


def test_too_little_data_gives_no_assessment():
    body = post({"name": "Sparse", "rating": 4.5, "product_count": 30}).json()  # 2 of 10 features
    assert body["available"] is False
    assert body["risk_level"] == "insufficient_evidence"
    assert body["risk_score"] is None
    assert body["evidence"] == []
    assert body["data_quality_status"] == "insufficient_features"


def test_empty_input_gives_no_assessment():
    body = post({"name": "Empty"}).json()
    assert body["available"] is False
    assert body["risk_level"] == "insufficient_evidence"
    assert body["data_quality_status"] == "no_features"


def test_all_zero_rating_distribution_counts_as_missing():
    payload = {**TYPICAL, "rating_distribution": {"1": 0, "2": 0, "3": 0, "4": 0, "5": 0}}
    body = post(payload).json()
    assert body["available"] is True
    assert {"pct_1star", "pct_5star"} <= set(body["missing_features"])


def test_unexpected_fields_are_ignored():
    r = post({**TYPICAL, "unknown_field": 123})
    assert r.status_code == 200


# ---------------------------------------------------------------- invalid input
@pytest.mark.parametrize("payload", [
    {"name": "x", "rating": 7},
    {"name": "x", "rating": -1},
    {"name": "x", "rating": "abc"},
    {"name": "x", "positive_rating_pct": 101},
    {"name": "x", "product_count": -5},
    {"name": "x", "account_age_days": -1},
    {"name": "x", "rating_distribution": {"5": -10}},   # rejected by the service (ValueError -> 422)
    {"rating": 4.5},                                     # name is required
    {"name": "x" * 201},                                 # name too long
])
def test_invalid_input_returns_422(payload):
    assert post(payload).status_code == 422


# ---------------------------------------------------------------- threshold boundary (predictor level)
class FixedScore:
    def __init__(self, score):
        self.score = score

    def predict_proba(self, X):
        return np.array([[1 - self.score, self.score]])


FULL_FEATURES = {name: 1.0 for name in sp.FEATURE_NAMES}


@pytest.mark.parametrize("delta,expected", [
    (0.0, "elevated_concern"),        # exactly at the threshold counts as flagged (>=)
    (-1e-6, "below_threshold"),
    (1e-6, "elevated_concern"),
])
def test_threshold_boundary(monkeypatch, delta, expected):
    monkeypatch.setattr(sp, "MODEL", FixedScore(sp.THRESHOLD + delta))
    assert sp.predict_seller_risk(FULL_FEATURES)["risk_level"] == expected


def test_predictor_rejects_unexpected_feature_names():
    with pytest.raises(ValueError):
        sp.predict_seller_risk({**FULL_FEATURES, "price_deviation": 0.3})


def test_predictor_treats_infinity_as_missing():
    result = sp.predict_seller_risk({**FULL_FEATURES, "rating": float("inf")})
    assert "rating" in result["missing_features"]
