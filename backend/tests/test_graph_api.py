"""Graph (review ring) module tests.  Run from the project root:   python -m pytest backend/tests -q"""
import random
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.app.main import app  # noqa: E402
from backend.app.services import graph_analysis as GA  # noqa: E402

client = TestClient(app)
URL = "/api/v1/analyze/graph"


def edges(pairs):
    return [{"reviewer_id": r, "product_id": p} for r, p in pairs]


def noise(n=300, n_prod=120, seed=1):
    rnd = random.Random(seed)
    return [(f"n{i}", f"p{rnd.randrange(n_prod)}") for i in range(n)]


RING = [(f"ring{i}", f"t{j}") for i in range(7) for j in range(4)]  # 7 accounts, the same 4 products


def test_empty_is_unavailable():
    j = client.post(URL, json={"edges": []}).json()
    assert j["available"] is False and j["risk_score"] is None


def test_single_product_cannot_check_rings_but_reports_repeats():
    pairs = [("a", "p1"), ("a", "p1"), ("a", "p1"), ("b", "p1"), ("c", "p1")]
    j = client.post(URL, json={"edges": edges(pairs)}).json()
    assert j["available"] is False and j["ring_check_possible"] is False and j["risk_score"] is None
    assert j["repeat_reviewers"] == [{"reviewer_id": "a", "product_id": "p1", "reviews": 3}]
    assert any(e["signal_name"] == "no_ring_check" for e in j["evidence"])


def test_injected_ring_is_found():
    j = client.post(URL, json={"edges": edges(noise() + RING), "focus_product_id": "t0"}).json()
    assert j["available"] is True and j["ring_check_possible"] is True
    assert len(j["flagged_communities"]) == 1
    assert set(j["flagged_communities"][0]["members"]) == {f"ring{i}" for i in range(7)}
    assert j["risk_score"] == 1.0  # every reviewer of t0 is in the ring
    assert any(e["signal_name"] == "coordinated_group" for e in j["evidence"])


def test_noise_only_has_nothing_flagged():
    j = client.post(URL, json={"edges": edges(noise(600, 80) + [("x", "p1"), ("x", "p2"), ("y", "p1"), ("y", "p2")])}).json()
    assert j["flagged_communities"] == []


def test_two_shared_products_are_not_enough():
    pairs = noise() + [(f"f{i}", f"s{j}") for i in range(4) for j in range(2)]  # friend group: 4 accounts, 2 products
    j = client.post(URL, json={"edges": edges(pairs + RING[:0] + [("m1", "q1"), ("m1", "q2"), ("m1", "q3"), ("m2", "q1"), ("m2", "q2"), ("m2", "q3"), ("m3", "q1"), ("m3", "q2"), ("m3", "q3")])}).json()
    assert all("f0" not in c["members"] for c in j["flagged_communities"])


def test_too_many_edges_rejected():
    big = edges([(f"r{i}", "p") for i in range(10001)])
    assert client.post(URL, json={"edges": big}).status_code == 422


def test_empty_ids_rejected():
    assert client.post(URL, json={"edges": [{"reviewer_id": "", "product_id": "p"}]}).status_code == 422


def test_huge_product_is_skipped_not_exploded():
    pairs = [(f"r{i}", "hub") for i in range(1000)] + [(f"r{i}", f"x{i % 7}") for i in range(1000)] + [(f"r{i}", f"y{i % 5}") for i in range(1000)]
    j = client.post(URL, json={"edges": edges(pairs)}).json()
    assert any("popular product" in lim for lim in j["limitations"])


def test_core_idf_downweights_popular_products():
    rare = [(f"a{i}", f"r{j}") for i in range(3) for j in range(3)]
    popular = [(f"b{i}", f"h{j}") for i in range(3) for j in range(3)] + [(f"z{k}", f"h{j}") for k in range(60) for j in range(3)]
    ca = GA.scored_communities(rare, "louvain", True, 3, 3)[0]
    cb = [c for c in GA.scored_communities(popular, "louvain", True, 3, 3)[0] if {"b0", "b1", "b2"} <= c[0]]
    assert ca and (not cb or ca[0][1] > cb[0][1])
