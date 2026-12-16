"""Security hardening of the local API.  Run from the project root:   python -m pytest backend/tests -q"""
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.app.demo_cases import CASES, GENUINE, product, reviews  # noqa: E402
from backend.app.main import app  # noqa: E402
from backend.app.services.graph_store import GraphStore  # noqa: E402

client = TestClient(app)


@pytest.fixture(autouse=True)
def temp_store(tmp_path, monkeypatch):
    monkeypatch.setenv("DARAZ_GRAPH_STORE", str(tmp_path / "store.sqlite3"))
    monkeypatch.delenv("DARAZ_GRAPH_INGEST", raising=False)
    return tmp_path / "store.sqlite3"


def test_no_cors_headers_for_a_foreign_web_page():
    r = client.post("/api/v1/analyze", json=CASES["clean"](), headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in {k.lower() for k in r.headers}


def test_cors_preflight_from_a_foreign_origin_is_not_approved():
    r = client.options("/api/v1/analyze", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST",
                                                   "Access-Control-Request-Headers": "content-type"})
    assert "access-control-allow-origin" not in {k.lower() for k in r.headers}


def test_dns_rebinding_host_header_is_rejected():
    r = client.get("/api/v1/health", headers={"Host": "attacker.example"})
    assert r.status_code == 400


def test_local_host_names_are_accepted():
    for host in ("127.0.0.1:8000", "localhost:8000"):
        assert client.get("/api/v1/health", headers={"Host": host}).status_code == 200


def test_oversized_body_is_refused():
    r = client.post("/api/v1/analyze", content=b"x" * 10, headers={"Content-Type": "application/json", "Content-Length": "4000000"})
    assert r.status_code == 413


def test_form_style_cross_site_post_is_not_accepted():
    # a plain HTML form / text post (no CORS preflight needed) must not be parsed as JSON
    r = client.post("/api/v1/analyze", content='{"product": {"name": "x", "url": "u"}}', headers={"Content-Type": "text/plain"})
    assert r.status_code == 422


def test_remember_reviewers_false_leaves_the_store_empty(temp_store):
    payload = {"product": product(), "reviews": reviews(GENUINE), "remember_reviewers": False}
    assert client.post("/api/v1/analyze", json=payload).status_code == 200
    assert GraphStore(temp_store).stats()["pairs"] == 0


def test_remember_reviewers_defaults_to_true(temp_store):
    assert client.post("/api/v1/analyze", json={"product": product(), "reviews": reviews(GENUINE)}).status_code == 200
    assert GraphStore(temp_store).stats()["pairs"] == len(GENUINE)
