"""Writes the demo cases of backend/app/demo_cases.py as JSON files (docs/demo_requests/*.json) to paste into
http://127.0.0.1:8000/docs  ->  POST /api/v1/analyze  ->  Try it out.   Run from the project root.
For the case "suspicious_everything" first run:  python ml/seed_graph_store.py --demo-ring"""
import json
import sys
for _stream in (sys.stdout, sys.stderr):  # Windows consoles use cp1252: never crash on emoji in printed review text
    try:
        _stream.reconfigure(errors="replace")
    except Exception:
        pass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.app.demo_cases import CASES  # noqa: E402

out = ROOT / "docs" / "demo_requests"
out.mkdir(parents=True, exist_ok=True)
for name, build in CASES.items():
    (out / f"{name}.json").write_text(json.dumps(build(), indent=2))
print(f"Wrote {len(CASES)} files to {out.relative_to(ROOT)}: " + ", ".join(CASES))
