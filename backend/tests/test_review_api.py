"""Review module tests.  Run from the project root:   python -m pytest backend/tests -q"""
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.app.main import app  # noqa: E402

client = TestClient(app)
URL = "/api/v1/analyze/reviews"

GENUINE = [
    (5, "Delivery took four days, the zip works fine and the stitching is solid. Colour matches the photos."),
    (4, "Size is slightly bigger than I expected but the fabric is nice. Packaging was good."),
    (3, "Average quality for the price, the strap feels thin. Arrived a day late."),
    (5, "Bought for my sister, she liked it. Seller answered my questions quickly before I ordered."),
    (2, "Colour faded after two washes, disappointed. Support offered a partial refund."),
    (4, "Good for daily office use, fits a 14 inch laptop with a little room to spare."),
]
SPAM = [(5, "Best product best seller highly recommended buy now!!!")] * 4 + [(5, "good")]


def body(pairs, day=None):
    return {"reviews": [
        {"rating": r, "text": t, **({"timestamp": f"2026-11-{day:02d}T10:00:00"} if day else {})} for r, t in pairs]}


def test_too_few_reviews_is_unavailable():
    r = client.post(URL, json=body(GENUINE[:3]))
    assert r.status_code == 200
    j = r.json()
    assert j["available"] is False and j["risk_score"] is None and j["limitations"]


def test_empty_batch_is_unavailable():
    assert client.post(URL, json={"reviews": []}).json()["available"] is False


def test_response_shape_and_ranges():
    j = client.post(URL, json=body(GENUINE)).json()
    assert j["available"] is True and j["total_reviews_analyzed"] == len(GENUINE)
    assert len(j["review_scores"]) == len(GENUINE)
    assert all(0 <= s <= 1 for s in j["review_scores"])
    assert 0 <= j["risk_score"] <= 1
    assert j["potentially_suspicious"] == len(j["suspicious_review_indices"])


def test_copy_paste_spam_scores_higher_than_genuine():
    spam = client.post(URL, json=body(SPAM + GENUINE[:2], day=5)).json()
    ok = client.post(URL, json=body(GENUINE)).json()
    assert spam["risk_score"] > ok["risk_score"]
    assert any(e["signal_name"] == "near_duplicate_wording" for e in spam["evidence"])


def test_works_without_timestamps_and_with_empty_texts():
    pairs = [(5, "")] * 5 + [(4, "ok")]
    j = client.post(URL, json=body(pairs)).json()
    assert j["available"] is True


def test_invalid_rating_rejected():
    assert client.post(URL, json={"reviews": [{"rating": 9, "text": "x"}]}).status_code == 422
