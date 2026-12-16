"""Trust engine (pure logic) and full /analyze tests.  Run from the project root:   python -m pytest backend/tests -q"""
import os
import sqlite3
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.app.main import app  # noqa: E402
from backend.app.services import trust_engine as te  # noqa: E402
from backend.app.services.graph_store import GraphStore  # noqa: E402

client = TestClient(app)


def mod(score, anchor=0.5, rel=1.0):
    return {"available": True, "score": score, "anchor": anchor, "reliability": rel, "evidence": []}


# ------------------------------------------------------------------ engine logic
def test_concern_is_half_at_the_alert_level_and_monotone():
    assert te.concern(0.48, 0.48) == pytest.approx(0.5)
    assert te.concern(0, 0.3) == 0 and te.concern(1, 0.3) == pytest.approx(1)
    xs = [te.concern(s / 20, 0.4) for s in range(21)]
    assert xs == sorted(xs)


def test_all_clean_is_low_risk():
    r = te.combine({"seller": mod(0.1, 0.48), "reviews": mod(0.1, 0.34), "product": mod(0.3, 0.9), "graph": mod(0, 0.1)})
    assert r["level"] == "Low risk" and not r["escalated"] and r["information"] == 1.0


def test_missing_module_is_reweighted_not_low_risk():
    full = te.combine({"seller": mod(0.9, 0.48), "reviews": mod(0.9, 0.34), "product": mod(0.9, 0.9), "graph": mod(0.9, 0.1)})
    part = te.combine({"seller": mod(0.9, 0.48), "reviews": mod(0.9, 0.34), "product": mod(0.9, 0.9), "graph": {"available": False}})
    assert part["information"] == 0.75
    assert sum(r["weight"] for r in part["rows"]) == pytest.approx(1.0)
    assert abs(part["score"] - full["score"]) < 0.1  # a missing module does not pull the score toward zero


def test_strong_alarm_escalates_to_at_least_moderate():
    r = te.combine({"seller": mod(0.97, 0.48), "reviews": mod(0.05, 0.34), "product": mod(0.2, 0.9), "graph": mod(0, 0.1)})
    assert r["escalated"] and r["escalation_modules"] == ["seller"]
    assert r["level"] in ("Moderate risk", "High risk", "Very high risk") and r["score"] >= te.ESCALATION_FLOOR


def test_lone_strong_alarm_is_capped_at_moderate_with_limited_information():
    r = te.combine({"seller": mod(0.99, 0.48)})
    assert r["level"] == "Moderate risk (limited information)" and r["score"] <= 0.49


def test_lone_mild_signal_is_insufficient_evidence():
    assert te.combine({"seller": mod(0.5, 0.48)})["level"] == te.INSUFFICIENT
    assert te.combine({})["level"] == te.INSUFFICIENT and te.combine({})["score"] is None


def test_lower_reliability_lowers_the_modules_weight():
    hi = te.combine({"seller": mod(0.9, 0.48, 1.0), "reviews": mod(0.1, 0.34, 1.0)})
    lo = te.combine({"seller": mod(0.9, 0.48, 0.3), "reviews": mod(0.1, 0.34, 1.0)})
    assert lo["rows"][0]["weight"] < hi["rows"][0]["weight"] and lo["score"] < hi["score"]


def test_summary_is_careful_with_wording():
    text = te.summarize(te.combine({"seller": mod(0.97, 0.48), "reviews": mod(0.9, 0.34), "product": mod(0.9, 0.9)}))
    assert "not proof of fraud" in text and "is fake" not in text.lower()


def test_evidence_ranking_puts_warnings_first_and_data_gaps_last():
    ev = {"seller": [{"module": "m", "signal_name": "a", "severity": "low", "description": "[data gap] x"},
                     {"module": "m", "signal_name": "b", "severity": "high", "description": "[observed] y"}]}
    ranked = te.rank_evidence(ev, te.combine({"seller": mod(0.9, 0.48), "reviews": mod(0.9, 0.34)}))
    assert ranked[0]["signal_name"] == "b" and ranked[-1]["signal_name"] == "a"


# ------------------------------------------------------------------ full /analyze
@pytest.fixture(autouse=True)
def temp_store(tmp_path, monkeypatch):
    monkeypatch.setenv("DARAZ_GRAPH_STORE", str(tmp_path / "store.sqlite3"))
    monkeypatch.delenv("DARAZ_GRAPH_INGEST", raising=False)
    return tmp_path / "store.sqlite3"


from backend.app.demo_cases import BAD_SELLER, CASES, COMPS, GENUINE, GOOD_SELLER, SPAM, VARIED, product, reviews  # noqa: E402


def analyze(payload):
    r = client.post("/api/v1/analyze", json=payload)
    assert r.status_code == 200, r.text
    return r.json()


def test_clean_listing_is_not_high_risk():
    j = analyze({"product": product(), "seller": GOOD_SELLER, "reviews": reviews(GENUINE)})
    assert j["assessment"] in ("Low risk", "Moderate risk") and j["overall_risk_score"] < 0.5
    assert len(j["module_contributions"]) == 4 and j["summary"] and j["limitations"]
    assert j["graph"]["available"] is False  # one product so far: no ring check possible


def test_suspicious_listing_scores_far_higher_than_clean(temp_store):
    store = GraphStore(temp_store)
    for k in range(4):  # the same 8 accounts reviewed 4 other products
        store.add(f"https://x.test/other{k}", [f"ring{i}" for i in range(8)])
    sus = CASES["suspicious_everything"]()
    clean = analyze({"product": product(), "seller": GOOD_SELLER, "reviews": reviews(GENUINE)})
    bad = analyze(sus)
    assert bad["overall_risk_score"] > clean["overall_risk_score"] + 0.3
    assert bad["assessment"] in ("High risk", "Very high risk") and bad["escalation"]
    assert bad["graph"]["available"] and bad["graph"]["flagged_communities"]
    assert bad["evidence"][0]["severity"] == "high"


def test_only_a_product_page_gives_insufficient_evidence():
    j = analyze({"product": product()})
    assert j["assessment"] == "Insufficient evidence" and j["information_completeness"] <= 0.25
    assert j["seller"]["available"] is False and j["reviews"]["available"] is False
    assert any("[data gap]" in e["description"] for e in j["evidence"])


def test_contributions_add_up_to_the_score_when_not_escalated():
    j = analyze({"product": product(), "seller": GOOD_SELLER, "reviews": reviews(GENUINE)})
    if not j["escalation"]:
        assert sum(c["contribution"] for c in j["module_contributions"] if c["available"]) == pytest.approx(j["overall_risk_score"], abs=0.01)
    assert sum(c["weight"] for c in j["module_contributions"]) == pytest.approx(1.0, abs=0.01)


def test_protective_seller_factors_are_not_ranked_as_warnings():
    j = analyze({"product": product(), "seller": GOOD_SELLER, "reviews": reviews(GENUINE)})
    for e in j["evidence"]:
        if "lowered the model" in e["description"]:
            assert e["severity"] == "low"


def test_reviewer_ids_are_stored_only_as_hashes(temp_store):
    analyze({"product": product(), "reviews": reviews(GENUINE)})
    raw = sqlite3.connect(temp_store).execute("SELECT reviewer FROM edges").fetchall()
    assert len(raw) == len(GENUINE) and all("user" not in r[0] and len(r[0]) == 24 for r in raw)
    assert b"user3" not in temp_store.read_bytes()


def test_ingestion_can_be_switched_off(temp_store, monkeypatch):
    monkeypatch.setenv("DARAZ_GRAPH_INGEST", "0")
    analyze({"product": product(), "reviews": reviews(GENUINE)})
    assert GraphStore(temp_store).stats()["pairs"] == 0


def test_no_reviewer_ids_is_a_data_gap_for_the_graph():
    j = analyze({"product": product(), "reviews": reviews(GENUINE, ids=False)})
    assert j["graph"]["available"] is False
    assert any(e["signal_name"] == "no_reviewer_ids" for e in j["graph"]["evidence"])


def test_store_failure_does_not_break_the_analysis(monkeypatch, tmp_path):
    monkeypatch.setenv("DARAZ_GRAPH_STORE", str(tmp_path))  # a directory, not a file: sqlite cannot open it
    j = analyze({"product": product(), "seller": GOOD_SELLER, "reviews": reviews(GENUINE)})
    assert j["graph"]["available"] is False and j["assessment"]


def test_invalid_input_is_rejected():
    assert client.post("/api/v1/analyze", json={"product": {"name": "x"}}).status_code == 422
