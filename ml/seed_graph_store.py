"""Fills the reviewer-network store (data/processed/graph_store.sqlite3) with data for the demo.   Run from the project root.

    python ml/seed_graph_store.py --daraz        add the (hashed) reviewers of the hand-labeled Daraz CSV
    python ml/seed_graph_store.py --demo-ring    add a SYNTHETIC review ring: 8 accounts ring0..ring7 that reviewed the same
                                                 5 demo products, plus 150 unrelated accounts, so the demo case
                                                 "suspicious_everything" (backend/app/demo_cases.py) shows the graph module
    python ml/seed_graph_store.py --stats        show what is stored
    python ml/seed_graph_store.py --reset        delete the store (and its key)
Ids are stored only as keyed hashes (see backend/app/services/graph_store.py). Demo-ring data is synthetic and says so in the notes.
"""
import argparse
import random
import sys
for _stream in (sys.stdout, sys.stderr):  # Windows consoles use cp1252: never crash on emoji in printed review text
    try:
        _stream.reconfigure(errors="replace")
    except Exception:
        pass
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.app.services.graph_store import GraphStore, default_path  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--daraz", action="store_true")
ap.add_argument("--demo-ring", action="store_true")
ap.add_argument("--stats", action="store_true")
ap.add_argument("--reset", action="store_true")
a = ap.parse_args()

if a.reset:
    for suffix in ("", ".key"):
        f = Path(str(default_path()) + suffix)
        if f.exists():
            f.unlink()
    print("Store deleted.")
    raise SystemExit(0)

store = GraphStore()
if a.daraz:
    d = pd.read_csv(ROOT / "data" / "raw" / "daraz_reviews_final_merged_labeled.csv", encoding="utf-8-sig")
    n = sum(store.add(f"daraz_csv:{title}", g["reviewer_hash"].astype(str)) for title, g in d.groupby("product_title"))
    print(f"Added {n} reviewer-product pairs from the Daraz CSV.")
if a.demo_ring:
    rnd = random.Random(7)
    ring = [f"ring{i}" for i in range(8)]
    for j in range(5):
        store.add(f"https://demo.test/ring_product_{j}", ring)
    for j in range(30):  # ordinary accounts, one or two products each
        store.add(f"https://demo.test/other_product_{j}", [f"shopper{rnd.randrange(150)}" for _ in range(6)])
    print("Added the synthetic demo ring (accounts ring0-ring7, products ring_product_0-4) and background shoppers.")
print("Store:", store.stats(), "at", store.path)
