"""Piece 9 (trust engine): what does combining the modules buy us, and how much do the weights matter?

There is NO end-to-end ground truth (no listing is labeled "bad overall"), so the engine cannot be validated like a model.
Two honest substitutes:
  1. SCENARIOS: six hand-built full requests run through the real modules and engine (does it behave sensibly?).
  2. SIMULATION: random "listings" whose module outputs are drawn from what each module actually produced on its own held-out
     data (seller probabilities on the test sellers, listing percentiles on the test listings, per-review scores from
     leave-one-product-out on the Daraz reviews). A listing is "bad" with probability 0.3 and each module is "involved" in
     the problem with probability 0.6 (assumptions). The graph module has no real distribution (no real rings): its outputs
     are STYLISED and labeled so. Everything here describes the combination logic, not real-world accuracy.
Then: combination rules compared, missing modules, sensitivity to involvement and to the weights, stability of the level.
Run from the project root:   python ml/trust_engine_eval.py
"""
import os
import sys
for _stream in (sys.stdout, sys.stderr):  # Windows consoles use cp1252: never crash on emoji in printed review text
    try:
        _stream.reconfigure(errors="replace")
    except Exception:
        pass
import tempfile
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["DARAZ_GRAPH_STORE"] = str(Path(tempfile.mkdtemp()) / "eval_store.sqlite3")  # never touch the real store
warnings.filterwarnings("ignore")

from backend.app import demo_cases  # noqa: E402
from backend.app.schemas import AnalyzeRequest  # noqa: E402
from backend.app.services import graph_store, trust_engine as te  # noqa: E402
from backend.app.services.analysis_service import GRAPH_ANCHOR, REVIEW_ANCHOR, analyze_all  # noqa: E402
from backend.app.services.review_features import FEATURES as RF, extract_features  # noqa: E402

MODELS, DOCS, FIG, PROC = ROOT / "backend" / "app" / "models", ROOT / "docs", ROOT / "docs" / "figures", ROOT / "data" / "processed"
FIG.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(42)

# ================================================================== 1. scenarios through the real modules
store = graph_store.GraphStore()
ring = [f"ring{i}" for i in range(8)]
for j in range(5):
    store.add(f"https://demo.test/ring_product_{j}", ring)
print("1) SCENARIOS (real modules + engine; the graph store holds a synthetic ring of 8 accounts that reviewed 5 other products)")
rows = []
for name, build in demo_cases.CASES.items():
    t = analyze_all(AnalyzeRequest(**build()), store)
    c = {m.module: m for m in t.module_contributions}
    rows.append({"case": name, "assessment": t.assessment, "score": t.overall_risk_score, "information": t.information_completeness,
                 "strong_alarm_from": t.escalation or "-",
                 **{f"{k}_concern": (None if c[k].concern is None else round(c[k].concern, 2)) for k in ("seller", "reviews", "product", "graph")}})
sc = pd.DataFrame(rows).set_index("case")
print(sc.to_string())
sc.to_csv(DOCS / "trust_engine_scenarios.csv")

# ================================================================== 2. module output pools (measured)
sa = joblib.load(MODELS / "seller_model_deployable.joblib")
sel = pd.read_csv(PROC / "sellers_split.csv")
sel = sel[sel["split"] == "test"]
sp = sa["model"].predict_proba(sel[sa["feature_names"]])[:, 1]
seller_pos, seller_neg = sp[sel["label"].values == 1], sp[sel["label"].values == 0]
SELLER_ANCHOR = sa["threshold"]

pa = joblib.load(MODELS / "product_model.joblib")
pf = pd.read_csv(PROC / "product_features.csv")
pf = pf[pf["split"] == "test"]
pp = np.searchsorted(np.sort(pa["reference_scores"]), pa["model"].score(pf[pa["feature_names"]].values)) / len(pa["reference_scores"])
prod_pos, prod_neg = pp[pf["label"].values == 1], pp[pf["label"].values == 0]
PRODUCT_ANCHOR = float(np.searchsorted(np.sort(pa["reference_scores"]), pa["threshold"]) / len(pa["reference_scores"]))

d = pd.read_csv(ROOT / "data" / "raw" / "daraz_reviews_final_merged_labeled.csv", encoding="utf-8-sig")
d["review_text"] = d["review_text"].fillna("").astype(str)
d["pid"] = pd.factorize(d["product_title"])[0]
dt = pd.to_datetime(d["review_date"].astype(str), format="%d %b %Y", errors="coerce")
d["_d"] = [x.date() if pd.notna(x) else None for x in dt]
parts = []
for _, g in d.groupby("pid", sort=False):
    f = extract_features(g["review_text"].tolist(), g["rating"].tolist(), g["_d"].tolist())
    f.index = g.index
    parts.append(f)
F = pd.concat(parts).loc[d.index]
lab = d["label"].isin(["genuine", "suspicious"]).values
yr = (d.loc[lab, "label"] == "suspicious").values.astype(int)
oof = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)), F.loc[lab, RF].values, yr,
                        groups=d.loc[lab, "pid"].values, cv=LeaveOneGroupOut(), method="predict_proba")[:, 1]
rev_pos, rev_neg = oof[yr == 1], oof[yr == 0]
REV_THR = joblib.load(MODELS / "review_model.joblib")["threshold"]
print(f"\n2) Measured pools: seller test scores ({len(seller_pos)} suspicious / {len(seller_neg)} legitimate), listing percentiles "
      f"({len(prod_pos)} / {len(prod_neg)}), per-review scores ({len(rev_pos)} / {len(rev_neg)}); alert anchors: seller {SELLER_ANCHOR:.2f}, "
      f"listing {PRODUCT_ANCHOR:.2f}, reviews {REVIEW_ANCHOR:.2f}, graph {GRAPH_ANCHOR:.2f}")
ANCH = np.array([SELLER_ANCHOR, REVIEW_ANCHOR, PRODUCT_ANCHOR, GRAPH_ANCHOR])
MODS = ["seller", "reviews", "product", "graph"]
P_AVAIL = np.array([0.8, 0.8, 0.9, 0.5])  # how often each module has a result on a real page (assumed; graph is the rarest)


def simulate(n, p_bad=0.3, p_inv=0.6, seed=0):
    r = np.random.default_rng(seed)
    bad = r.random(n) < p_bad
    inv = (r.random((n, 4)) < p_inv) & bad[:, None]
    for i in np.where(bad & ~inv.any(1))[0]:
        inv[i, r.integers(4)] = True
    score = np.zeros((n, 4)); rel = np.ones((n, 4))
    avail = r.random((n, 4)) < P_AVAIL
    for i in range(n):
        score[i, 0] = r.choice(seller_pos if inv[i, 0] else seller_neg); rel[i, 0] = r.uniform(0.5, 1)
        k = int(r.integers(5, 61)); ks = round(0.4 * k) if inv[i, 1] else 0
        s = np.r_[r.choice(rev_pos, ks), r.choice(rev_neg, k - ks)]
        score[i, 1] = (s >= REV_THR).mean(); rel[i, 1] = min(1, k / 30)
        score[i, 2] = r.choice(prod_pos if inv[i, 2] else prod_neg); rel[i, 2] = r.uniform(0.5, 1)
        score[i, 3] = r.uniform(0.15, 0.6) if inv[i, 3] else (0.0 if r.random() < 0.9 else r.uniform(0, 0.08))  # STYLISED
    C = np.vectorize(te.concern)(score, ANCH[None, :])
    return dict(bad=bad, C=C, R=rel, A=avail, inv=inv)


def rules(sim, w=None):
    C, R, A = sim["C"], sim["R"], sim["A"]
    w = np.full(4, 0.25) if w is None else w
    eff = w[None, :] * R * A
    s_eff = eff.sum(1)
    mean = np.where(s_eff > 0, (eff * C).sum(1) / np.maximum(s_eff, 1e-12), 0.0)
    alarm = ((C >= te.STRONG_ALARM) & A).any(1)
    return {"Seller only": np.where(A[:, 0], C[:, 0], 0.0),
            "Reviews only": np.where(A[:, 1], C[:, 1], 0.0),
            "Max concern": np.where(A, C, 0.0).max(1),
            "Noisy-OR": 1 - np.prod(1 - np.where(A, C * R, 0.0), axis=1),
            "Weighted mean": mean,
            "Trust engine (mean + escalation)": np.where(alarm, np.maximum(mean, te.ESCALATION_FLOOR), mean)}


def evaluate(sim, scores):
    keep = sim["A"].any(1)
    out = {}
    for name, s in scores.items():
        y, v = sim["bad"][keep], s[keep]
        thr = np.percentile(v[~y], 90)  # alert level with a 10% false-alarm rate on good listings
        out[name] = {"AUC": roc_auc_score(y, v), "recall at 10% false alarms": (v[y] > thr).mean()}
    return pd.DataFrame(out).T


N = 4000
sim = simulate(N, seed=1)
print(f"\n3) SIMULATION of {N} listings (30% bad; each module involved in a bad listing with probability 0.6; graph module stylised)")
res = evaluate(sim, rules(sim)).round(3)
print(res.to_string())
res.to_csv(DOCS / "trust_engine_rules.csv")

# the decision users actually see: the LEVEL (including "Insufficient evidence" when under 40% of the information is there)
C, R, A = sim["C"], sim["R"], sim["A"]
eng = rules(sim)["Trust engine (mean + escalation)"]
info = (0.25 * R * A).sum(1) / 1.0
alarm = ((C >= te.STRONG_ALARM) & A).any(1)
insufficient = (info < te.MIN_INFORMATION) & ~alarm
ok = A.any(1) & ~insufficient
bad = sim["bad"]
print(f"\n   Operating point of the LEVELS ({insufficient[A.any(1)].mean():.1%} of listings end as 'Insufficient evidence'; the rest below):")
oprows = {}
for label, cut in (("Moderate or higher (score >= 0.25)", 0.25), ("High or higher (score >= 0.50)", 0.50), ("Very high (score >= 0.75)", 0.75)):
    flag = (eng >= cut) & ok
    oprows[label] = {"recall (bad listings flagged)": flag[ok & bad].mean(), "false alarms (good listings flagged)": flag[ok & ~bad].mean(),
                     "precision": flag[ok & bad].sum() / max(flag[ok].sum(), 1)}
op = pd.DataFrame(oprows).T.round(3)
print(op.to_string())
op.to_csv(DOCS / "trust_engine_operating_points.csv")

print("\n   Same comparison by how many modules were available (AUC):")
n_av = sim["A"].sum(1)
by = {}
for k in (1, 2, 3, 4):
    m = n_av == k
    if m.sum() > 100:
        sub = {kk: (v[m]) for kk, v in rules(sim).items()}
        s2 = {"bad": sim["bad"][m], "A": sim["A"][m]}
        by[f"{k} module(s), n={int(m.sum())}"] = {n: roc_auc_score(s2["bad"], v) for n, v in sub.items()}
bydf = pd.DataFrame(by).round(3)
print(bydf.to_string())
bydf.to_csv(DOCS / "trust_engine_by_modules_available.csv")

print("\n   How much does it depend on how many modules are involved in a bad listing? (AUC)")
inv_rows = {}
for p_inv in (0.3, 0.6, 0.9):
    s = simulate(2500, p_inv=p_inv, seed=2)
    inv_rows[f"involved {p_inv:.1f}"] = evaluate(s, rules(s))["AUC"]
invdf = pd.DataFrame(inv_rows).round(3)
print(invdf.to_string())
invdf.to_csv(DOCS / "trust_engine_involvement.csv")

# ================================================================== 4. weights: sensitivity and level stability
print("\n4) Sensitivity to the module weights (1000 random weight sets around equal weights, Dirichlet alpha 8):")
W = rng.dirichlet(np.full(4, 8.0), 1000)
aucs = np.array([roc_auc_score(sim["bad"][sim["A"].any(1)], rules(sim, w)["Trust engine (mean + escalation)"][sim["A"].any(1)]) for w in W])
eq = res.loc["Trust engine (mean + escalation)", "AUC"]
print(f"   engine AUC with equal weights {eq:.3f}; across random weights: min {aucs.min():.3f}, 5th pct {np.percentile(aucs, 5):.3f}, "
      f"median {np.median(aucs):.3f}, 95th pct {np.percentile(aucs, 95):.3f}, max {aucs.max():.3f}")
print(f"   best random weights gain at most {aucs.max() - eq:+.3f} AUC over equal weights (in the same simulation they were tuned on: an upper bound)")
corner = {}
for i, m in enumerate(MODS):
    w = np.full(4, 0.1); w[i] = 0.7
    corner[f"70% on {m}"] = roc_auc_score(sim["bad"][sim["A"].any(1)], rules(sim, w)["Trust engine (mean + escalation)"][sim["A"].any(1)])
print("   extreme weights (70% on one module): " + ", ".join(f"{k} {v:.3f}" for k, v in corner.items()))


def levels(score):
    return np.digitize(score, [0.25, 0.5, 0.75])


base_lv = levels(rules(sim)["Trust engine (mean + escalation)"])
flip, big = [], []
for w in W[:200]:
    lv = levels(rules(sim, w)["Trust engine (mean + escalation)"])
    keep = sim["A"].any(1)
    flip.append((lv != base_lv)[keep].mean()); big.append((np.abs(lv - base_lv) > 1)[keep].mean())
print(f"   level stability under random weights: on average {np.mean(flip):.1%} of listings change level (Low/Moderate/High/Very high), "
      f"{np.mean(big):.2%} change by more than one level")
pd.DataFrame({"engine_auc_equal_weights": [eq], "auc_min": [aucs.min()], "auc_p5": [np.percentile(aucs, 5)], "auc_median": [np.median(aucs)],
              "auc_p95": [np.percentile(aucs, 95)], "auc_max": [aucs.max()], "level_change_share": [np.mean(flip)],
              "level_change_more_than_one": [np.mean(big)]}).round(4).to_csv(DOCS / "trust_engine_weight_sensitivity.csv", index=False)

# ================================================================== 5. figures
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
res["AUC"].sort_values().plot.barh(ax=ax[0], color="steelblue"); ax[0].set_xlim(0.5, 1); ax[0].set_title("Combination rules (simulation): ROC-AUC")
ax[1].hist(aucs, bins=30, color="gray"); ax[1].axvline(eq, color="crimson", label="equal weights"); ax[1].legend()
ax[1].set_title("Engine AUC under 1000 random weight sets"); ax[1].set_xlabel("ROC-AUC")
plt.tight_layout(); plt.savefig(FIG / "trust_engine_eval.png", dpi=150); plt.close()
print("\nTables docs/trust_engine_*.csv, figure docs/figures/trust_engine_eval.png")
