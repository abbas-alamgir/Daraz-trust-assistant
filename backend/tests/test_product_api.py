"""Product (listing anomaly) module tests.  Run from the project root:   python -m pytest backend/tests -q"""
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.app.main import app  # noqa: E402
from backend.app.services.product_features import description_stats, price_features  # noqa: E402

client = TestClient(app)
URL = "/api/v1/analyze/product"
COMPS = [3800, 4100, 3950, 4300, 4000, 4200, 3900, 4050]
VARIED = " ".join(f"feature{i} detail{i % 9} spec{i} material{i * 3} size{i % 5}" for i in range(80))


def listing(**kw):
    base = {"name": "Leather handbag", "url": "https://example.test/p/1", "price": 4000, "original_price": 4900,
            "spec_count": 9, "description": VARIED, "image_urls": [f"https://img.test/{i}.jpg" for i in range(5)],
            "comparable_prices": COMPS}
    base.update(kw)
    return base


SUSPICIOUS = listing(price=1100, original_price=6500, spec_count=2, description="best product buy now " * 40,
                     image_urls=["https://img.test/1.jpg"])


def post(payload):
    return client.post(URL, json=payload)


def test_typical_listing_not_flagged():
    j = post(listing()).json()
    assert j["available"] is True and j["data_quality_status"] == "complete" and j["data_completeness"] == 1.0
    assert j["risk_level"] == "below_threshold" and 0 <= j["risk_score"] <= 1


def test_suspicious_listing_scores_higher_and_is_flagged():
    typical, odd = post(listing()).json(), post(SUSPICIOUS).json()
    assert odd["risk_score"] > typical["risk_score"]
    assert odd["risk_level"] == "elevated_concern"
    assert any(e["description"].startswith("[observed]") and "below the median" in e["description"] for e in odd["evidence"])


def test_real_discount_alone_is_not_flagged():
    # a genuine sale: moderately cheaper, normal descriptions and specs
    j = post(listing(price=3000, original_price=4400)).json()
    assert j["risk_level"] == "below_threshold"


def test_missing_details_reduce_completeness_but_still_work():
    j = post(listing(original_price=None, spec_count=None)).json()
    assert j["available"] is True and j["data_quality_status"] == "partial"
    assert set(j["missing_features"]) == {"discount_pct", "spec_count"}
    assert any(e["signal_name"] == "missing_data" for e in j["evidence"])


def test_too_little_information_is_unavailable():
    j = post({"name": "x", "url": "u", "price": 4000, "comparable_prices": COMPS}).json()
    assert j["available"] is False and j["risk_score"] is None and j["risk_level"] == "insufficient_evidence"


def test_too_few_comparables_makes_price_unknown():
    j = post(listing(comparable_prices=[3900, 4000])).json()
    assert "log_rel_price" in j["missing_features"] and "robust_z" in j["missing_features"]


def test_negative_price_rejected():
    assert post(listing(price=-5)).status_code == 422


def test_root_redirects_to_docs():
    r = client.get("/", follow_redirects=False)
    assert r.status_code in (302, 307) and r.headers["location"] == "/docs"


def test_feature_helpers():
    lrp, z = price_features(2000, COMPS)
    assert lrp < -0.5 and z < -3
    length, rep = description_stats("buy now buy now buy now buy now buy now buy now")
    assert rep > 0.5 and length > 0
