"""Piece 6 (real-data check): score hand-collected Daraz listings with the SERVED product model.

Collect by hand (permitted access only, small scale, no crawling): for about 8-10 products (e.g. "phone case
iPhone 13", "men's wallet"), copy 6-12 comparable listings each into  data/raw/daraz_listings.csv  with the columns of
data/raw/daraz_listings_template.csv:
    group_id (same for comparable listings), name, price, original_price (blank if none), spec_count (blank if
    unknown), n_images, description (paste the text; blank if none)
The model sees, for each listing, the OTHER listings of its group as comparables.

Output: listings ranked by anomaly percentile, written to data/processed/daraz_listings_scored.csv with an empty
column human_verdict. Look at the top flagged listings yourself, fill human_verdict (suspicious / ok / unsure), and
run this script again: it then prints how many of the flagged listings you agree with (precision of the flags).
This is a sanity check on a few dozen listings, NOT an accuracy measurement.

Run from the project root:   python ml/product_real_check.py
"""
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
from backend.app.schemas import ProductIn  # noqa: E402
from backend.app.services.product_service import analyze_product  # noqa: E402

SRC = ROOT / "data" / "raw" / "daraz_listings.csv"
OUT = ROOT / "data" / "processed" / "daraz_listings_scored.csv"
if not SRC.exists():
    raise SystemExit(f"Collect listings into {SRC} first (columns: see data/raw/daraz_listings_template.csv).")


def opt(v):
    return None if pd.isna(v) else v


df = pd.read_csv(SRC, encoding="utf-8-sig")
rows = []
for gid, g in df.groupby("group_id"):
    if len(g) < 4:
        print(f"Skipping group {gid}: only {len(g)} listings (need at least 4 so each has 3 comparables).")
        continue
    for idx, r in g.iterrows():
        comps = [float(x) for x in g.drop(index=idx)["price"].dropna()]
        res = analyze_product(ProductIn(
            name=str(r["name"])[:500], url="local", price=opt(r["price"]), original_price=opt(r.get("original_price")),
            spec_count=None if pd.isna(r.get("spec_count")) else int(r["spec_count"]),
            description=opt(r.get("description")),
            image_urls=[f"img{k}" for k in range(int(r["n_images"]))] if not pd.isna(r.get("n_images")) else [],
            comparable_prices=comps))
        rows.append({"group_id": gid, "name": str(r["name"])[:60], "price": r["price"], "available": res.available,
                     "risk_score": res.risk_score, "risk_level": res.risk_level,
                     "why": " | ".join(e.description for e in res.evidence if e.description.startswith("[observed]"))[:300]})

out = pd.DataFrame(rows).sort_values("risk_score", ascending=False, na_position="last")
out["human_verdict"] = ""
if OUT.exists():  # keep verdicts already filled in
    old = pd.read_csv(OUT).set_index(["group_id", "name"])["human_verdict"].fillna("")
    out["human_verdict"] = [old.get((g, n), "") for g, n in zip(out["group_id"], out["name"])]
OUT.parent.mkdir(parents=True, exist_ok=True)
out.to_csv(OUT, index=False)

print(f"Scored {int(out['available'].sum())} of {len(out)} listings; flagged: {int((out['risk_level'] == 'elevated_concern').sum())}")
print(out.head(15)[["group_id", "name", "price", "risk_score", "risk_level"]].to_string(index=False))
judged = out[(out["risk_level"] == "elevated_concern") & out["human_verdict"].isin(["suspicious", "ok", "unsure"])]
if len(judged):
    agree = (judged["human_verdict"] == "suspicious").sum()
    print(f"\nOf {len(judged)} flagged listings you judged, {agree} look suspicious to you ({agree / len(judged):.0%}); "
          f"{(judged['human_verdict'] == 'unsure').sum()} unsure. Report as a small sanity check only.")
else:
    print(f"\nOpen {OUT.relative_to(ROOT)}, fill human_verdict for the flagged rows, and run this script again.")
