"""Writes real TrustReport examples (clean, suspicious) from the backend into extension/tests/fixtures/, so the extension's
panel tests render genuine API output.   Run from the project root:   python ml/make_extension_fixtures.py"""
import json
import os
import sys
for _stream in (sys.stdout, sys.stderr):  # Windows consoles use cp1252: never crash on emoji in printed review text
    try:
        _stream.reconfigure(errors="replace")
    except Exception:
        pass
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["DARAZ_GRAPH_STORE"] = str(Path(tempfile.mkdtemp()) / "fixture_store.sqlite3")  # never touch the real store

from backend.app import demo_cases  # noqa: E402
from backend.app.schemas import AnalyzeRequest  # noqa: E402
from backend.app.services.analysis_service import analyze_all  # noqa: E402
from backend.app.services.graph_store import GraphStore  # noqa: E402

store = GraphStore()
for j in range(5):
    store.add(f"https://demo.test/ring_product_{j}", [f"ring{i}" for i in range(8)])
out = ROOT / "extension" / "tests" / "fixtures"
for name in ("clean", "suspicious_everything", "product_page_only"):
    report = analyze_all(AnalyzeRequest(**demo_cases.CASES[name]()), store)
    (out / f"report_{name}.json").write_text(report.model_dump_json(indent=1))
print("Wrote report fixtures to", out.relative_to(ROOT))
