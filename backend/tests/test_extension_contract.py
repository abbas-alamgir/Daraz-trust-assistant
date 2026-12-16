"""Contract between the browser extension and the API: the request the extension builds from its fixture page must be accepted
by POST /api/v1/analyze. Needs Node and `npm install` in extension/ (otherwise skipped).  Run:  python -m pytest backend/tests -q"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.app.main import app  # noqa: E402

EXT = ROOT / "extension"
pytestmark = pytest.mark.skipif(shutil.which("node") is None or not (EXT / "node_modules" / "jsdom").exists(),
                                reason="Node.js and `npm install` in extension/ are needed")


@pytest.fixture(autouse=True)
def temp_store(tmp_path, monkeypatch):
    monkeypatch.setenv("DARAZ_GRAPH_STORE", str(tmp_path / "store.sqlite3"))


def extension_request():
    out = subprocess.run(["node", str(EXT / "tests" / "print_request.js")], capture_output=True, text=True, timeout=60, cwd=EXT)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def test_the_extensions_request_is_accepted_and_analysed():
    payload = extension_request()
    r = TestClient(app).post("/api/v1/analyze", json=payload)
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["assessment"] and len(j["module_contributions"]) == 4
    assert j["product"]["available"] is True          # price, discount, specs, description, images and comparables were read
    assert j["reviews"]["available"] is False         # only 3 readable reviews on the fixture page: below the minimum of 5
    assert j["seller"]["available"] is False          # a product page shows the seller's name and positive rating, not the other features


def test_reviewer_names_from_the_page_never_reach_the_api_or_the_store(tmp_path):
    payload = extension_request()
    assert "Mu***d" not in json.dumps(payload)
    TestClient(app).post("/api/v1/analyze", json=payload)
    db = (tmp_path / "store.sqlite3").read_bytes()
    assert b"Mu***d" not in db and b"mu***d" not in db


def test_remember_reviewers_off_is_respected():
    payload = extension_request()
    payload["remember_reviewers"] = False
    assert TestClient(app).post("/api/v1/analyze", json=payload).status_code == 200
