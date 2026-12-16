"""Piece 8: reviewer-product graph analysis and review-ring (community) detection.

Real Daraz data has almost no cross-product structure (about 15 of 260 reviewers touch 2+ products), so a method cannot be
TRAINED or fairly TESTED on it. Plan:
  1. Describe the real graph and check whether graph signals relate to the human labels (they do not).
  2. Build a SYNTHETIC benchmark with injected review rings AND the hard cases that fool naive detectors: "power users"
     (genuine, review many products), friend groups (genuine, 3-4 people reviewing the same 2 products), popular products.
  3. Compare methods. EVERY method, baselines included, gets its settings (threshold tau, and for graph methods the
     minimum number of shared products) tuned on VALIDATION graphs (seeds 0-5); results are reported on TEST graphs
     (seeds 100-105, 18 difficulty settings) used once.
  4. Catalogue size is an explicit factor: coincidental overlap between genuine reviewers depends on how many products
     they choose from. Primary benchmark: 300 products; sensitivity: 60 (very dense) and 1500 (sparse).
  5. Apply the chosen method to the real graph and look at what it flags.
History, disclosed: a first run used only 60 products and fixed min_shared=2 for graph methods while tuning the baseline;
a degree rule then beat all graph methods (F1 0.57 vs 0.31). Both choices were unfair/unrealistic and were changed.
Everything about ring detection is a proof of concept on synthetic data.
Run from the project root:   python ml/graph_analysis.py          (about 4 minutes; stages cached in data/processed)
"""
import argparse
import json
import pickle
import sys
for _stream in (sys.stdout, sys.stderr):  # Windows consoles use cp1252: never crash on emoji in printed review text
    try:
        _stream.reconfigure(errors="replace")
    except Exception:
        pass
import time
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.app.services import graph_analysis as GA  # noqa: E402

DOCS, FIG = ROOT / "docs", ROOT / "docs" / "figures"
RAW = ROOT / "data" / "raw" / "daraz_reviews_final_merged_labeled.csv"
OUT_PARAMS = ROOT / "backend" / "app" / "models" / "graph_params.json"
FIG.mkdir(parents=True, exist_ok=True)
t0 = time.time()

# ================================================================== 1. real graph
d = pd.read_csv(RAW, encoding="utf-8-sig")
d["pid"] = pd.factorize(d["product_title"])[0]
by_rev, by_prod = GA.index_edges(zip(d["reviewer_hash"], d["pid"]))
n_multi = sum(len(p) >= 2 for p in by_rev.values())
g_real = GA.coreview_graph(by_rev, by_prod, 2, True)
print(f"1) REAL graph: {len(d)} reviews, {len(by_rev)} reviewers, {len(by_prod)} products; reviewers with 2+ products: {n_multi}; "
      f"co-review links (2+ shared products): {g_real.number_of_edges()} among {g_real.number_of_nodes()} reviewers")
rep = GA.repeat_reviews(zip(d["reviewer_hash"], d["pid"]))
d["repeat"] = [(r, p) in {(a, b) for a, b, _ in rep} for r, p in zip(d["reviewer_hash"], d["pid"])]
lab = d["label"].isin(["genuine", "suspicious"])
y = (d["label"] == "suspicious").astype(int)
m5 = lab & (d["rating"] == 5)
nprod = d["reviewer_hash"].map({r: len(p) for r, p in by_rev.items()})
print(f"   same account, same product, several reviews: {len(rep)} account-product pairs ({int(d['repeat'].sum())} reviews)")
print(f"   suspicious share among labeled repeat reviews {y[lab & d['repeat']].mean():.2f} vs others {y[lab & ~d['repeat']].mean():.2f}; "
      f"AUC on 5-star-only: repeat {roc_auc_score(y[m5], d['repeat'][m5]):.2f}, products-per-reviewer {roc_auc_score(y[m5], nprod[m5]):.2f}")
print("   -> neither graph signal relates to the human labels; several repeats are months apart (shared masked names?).")

# ================================================================== 2. synthetic benchmark
ap = argparse.ArgumentParser()
ap.add_argument("--stage", choices=["val", "test", "sens", "report", "all"], default="all")
ARGS = ap.parse_args()
CACHE = ROOT / "data" / "processed"
CACHE.mkdir(parents=True, exist_ok=True)
N_GENUINE, PRIMARY_P = 1500, 300


def make_graph(seed, n_prod=PRIMARY_P, ring_size=(3, 15), p_cover=1.0, camo=2.0, n_rings=6):
    rng = np.random.default_rng(seed)
    pop = 1.0 / np.arange(1, n_prod + 1) ** 0.9
    pop /= pop.sum()
    edges, role, ring_of = [], {}, {}

    def add(r, prods, kind):
        role[r] = kind
        edges.extend((r, int(p)) for p in prods)

    for i in range(N_GENUINE):                      # ordinary genuine reviewers: mostly one product, by popularity
        add(f"g{i}", rng.choice(n_prod, min(1 + rng.poisson(0.3), n_prod), replace=False, p=pop), "genuine")
    for i in range(45):                             # power users: genuine but review many products
        add(f"pw{i}", rng.choice(n_prod, rng.integers(4, 11), replace=False, p=pop), "power user")
    for gi in range(8):                             # friend groups: genuine people who bought the same 2 products
        prods = rng.choice(n_prod, 2, replace=False, p=pop)
        for i in range(rng.integers(3, 5)):
            add(f"f{gi}_{i}", prods, "friend group")
    for ri in range(n_rings):                       # review rings: coordinated accounts
        targets = rng.choice(n_prod, rng.integers(3, 7), replace=False)
        for i in range(rng.integers(ring_size[0], ring_size[1] + 1)):
            prods = {int(t) for t in targets if rng.random() < p_cover}
            prods |= {int(p) for p in rng.choice(n_prod, min(rng.poisson(camo), n_prod), replace=False, p=pop)}
            if prods:
                add(f"ring{ri}_{i}", prods, "ring")
                ring_of[f"ring{ri}_{i}"] = ri
    return edges, role, ring_of


MIN_SHARED = (2, 3, 4)
# name -> (algorithm, popularity weighting) ; None = reviewer degree
GRAPH_METHODS = {
    "Co-review neighbours (no community detection)": ("neighbors", True),
    "Connected components (IDF)": ("components", True),
    "Louvain (IDF)": ("louvain", True),
    "Louvain (no IDF, shared count)": ("louvain", False),
    "Label propagation (IDF)": ("lpa", True),
}
DEGREE = "Degree (products per reviewer)"
ALL_METHODS = [DEGREE] + list(GRAPH_METHODS)
TAUS = {DEGREE: [2, 3, 4, 5, 6, 8, 10], "Co-review neighbours (no community detection)": [1, 2, 3, 4, 6, 8, 12]}
DEFAULT_TAUS = [0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2, 3, 4, 6]


def run_methods(edges):
    """Per method and min_shared: community list [(members, score)] (or a score dict). The threshold is applied later."""
    by_rev_, by_prod_ = GA.index_edges(edges)
    out = {DEGREE: {None: ("degree", {r: len(p) for r, p in by_rev_.items()})}}
    graphs = {(ms, idf): GA.coreview_graph(by_rev_, by_prod_, ms, idf) for ms in MIN_SHARED for idf in (True, False)}
    for name, (algo, idf) in GRAPH_METHODS.items():
        out[name] = {}
        for ms in MIN_SHARED:
            g_ = graphs[(ms, idf)]
            if algo == "neighbors":
                out[name][ms] = ("degree", {n: g_.degree(n) for n in g_})
            else:
                comms = [(c, GA.community_score(g_, c)) for c in GA.find_communities(g_, algo, 42) if len(c) >= 3]
                out[name][ms] = ("comms", comms)
    return out


def evaluate(kind, obj, tau, reviewers, truth, ring_of, role):
    if kind == "degree":
        flagged = {r for r, v in obj.items() if v >= tau}
        score = {r: float(v) for r, v in obj.items()}
        comms_f = []
    else:
        comms_f = [c for c, s_ in obj if s_ >= tau]
        flagged = set().union(*comms_f) if comms_f else set()
        score = {r: s_ for c, s_ in obj for r in c}
    tp = len(flagged & truth)
    prec, rec = tp / max(len(flagged), 1), tp / max(len(truth), 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    apr = average_precision_score([r in truth for r in reviewers], [score.get(r, 0.0) for r in reviewers])
    rings = defaultdict(set)
    for r, k in ring_of.items():
        rings[k].add(r)
    rec_rings = np.nan if kind == "degree" else np.mean([any(len(c & m) >= 0.7 * len(m) for c in comms_f) for m in rings.values()])
    pure = np.nan if kind == "degree" or not comms_f else np.mean(
        [max(np.bincount([ring_of.get(r, -1) + 1 for r in c])[1:], default=0) >= 0.7 * len(c) for c in comms_f])
    fp_role = defaultdict(int)
    for r in flagged - truth:
        fp_role[role[r]] += 1
    return dict(precision=prec, recall=rec, f1=f1, pr_auc=apr, ring_recall=rec_rings, community_purity=pure), fp_role


def make_set(seeds, settings, n_prod=PRIMARY_P):
    out = []
    for seed in seeds:
        for (pc, camo, rs) in settings:
            edges, role, ring_of = make_graph(seed * 1000 + int(pc * 10) * 17 + int(camo) * 3 + rs[0] + n_prod, n_prod, rs, pc, camo)
            out.append(dict(pc=pc, camo=camo, ring=("small 3-5" if rs[1] <= 5 else "large 8-15" if rs[0] >= 8 else "mixed 3-15"),
                            n_prod=n_prod, edges=edges, role=role, ring_of=ring_of, truth=set(ring_of), reviewers=list(role),
                            res=run_methods(edges)))
    return out


VAL_SETTINGS = [(pc, camo, (3, 15)) for pc in (1.0, 0.7) for camo in (0, 2, 5)]
TEST_SETTINGS = [(pc, camo, rs) for pc in (1.0, 0.7, 0.5) for camo in (0, 2, 5) for rs in ((3, 5), (8, 15))]
SENS_SETTINGS = [(0.7, 2, (3, 15))]
STAGES = {"val": (range(6), VAL_SETTINGS, PRIMARY_P), "test": (range(100, 106), TEST_SETTINGS, PRIMARY_P)}

print("\n2) Synthetic benchmark", flush=True)
for stage in ("val", "test"):
    if ARGS.stage in (stage, "all"):
        seeds, settings, npd = STAGES[stage]
        data = make_set(seeds, settings, npd)
        pickle.dump(data, open(CACHE / f"graph_cache_{stage}.pkl", "wb"))
        print(f"   built {len(data)} {stage} graphs ({time.time() - t0:.0f}s)", flush=True)
if ARGS.stage in ("sens", "all"):
    sens = {npd: make_set(range(200, 206), SENS_SETTINGS, npd) for npd in (60, PRIMARY_P, 1500)}
    pickle.dump(sens, open(CACHE / "graph_cache_sens.pkl", "wb"))
    print(f"   built sensitivity graphs ({time.time() - t0:.0f}s)", flush=True)
if ARGS.stage not in ("report", "all"):
    sys.exit(0)

val = pickle.load(open(CACHE / "graph_cache_val.pkl", "rb"))
test = pickle.load(open(CACHE / "graph_cache_test.pkl", "rb"))
sens = pickle.load(open(CACHE / "graph_cache_sens.pkl", "rb"))
g0 = test[0]
print(f"   {len(val)} validation graphs, {len(test)} test graphs, {PRIMARY_P} products; example: {len(g0['reviewers'])} reviewers "
      f"({len(g0['truth'])} in rings), {len(g0['edges'])} reviews")


def mean_metrics(graphs, name, ms, tau):
    rows = []
    for g in graphs:
        kind, obj = g["res"][name][ms]
        m, _ = evaluate(kind, obj, tau, g["reviewers"], g["truth"], g["ring_of"], g["role"])
        rows.append(m)
    return pd.DataFrame(rows).mean()


def grid(name):
    return [(ms, t) for ms in (MIN_SHARED if name != DEGREE else (None,)) for t in TAUS.get(name, DEFAULT_TAUS)]


chosen, val_rows = {}, []
for name in ALL_METHODS:
    best = max(((mean_metrics(val, name, ms, t)["f1"], ms, t) for ms, t in grid(name)), key=lambda x: x[0])
    chosen[name] = (best[1], best[2])
    val_rows.append({"method": name, "min_shared": best[1], "tau": best[2], **mean_metrics(val, name, *chosen[name]).round(3).to_dict()})
vtab = pd.DataFrame(val_rows).set_index("method")
print("\n   VALIDATION (min_shared and tau chosen here, per method, to maximise F1):")
print(vtab.to_string())
vtab.to_csv(DOCS / "graph_benchmark_val.csv")

trows = [{"method": n, "min_shared": chosen[n][0], "tau": chosen[n][1], **mean_metrics(test, n, *chosen[n]).round(3).to_dict()} for n in ALL_METHODS]
ttab = pd.DataFrame(trows).set_index("method")
print(f"\n   TEST ({len(test)} graphs: 18 difficulty settings x 6 seeds, used once, parameters from validation):")
print(ttab.to_string())
ttab.to_csv(DOCS / "graph_benchmark_test.csv")

comm_methods = [m for m in GRAPH_METHODS if GRAPH_METHODS[m][0] not in ("neighbors",)]
served = vtab.loc[comm_methods, "f1"].idxmax()
algo, idf_s = GRAPH_METHODS[served]
ms_s, tau = chosen[served]
print(f"\n   Community-detection method chosen on validation F1: {served} (min_shared={ms_s}, tau={tau}).")

# --- by difficulty, chosen vs degree vs neighbours
rows = []
for g in test:
    for name in (served, DEGREE):
        kind, obj = g["res"][name][chosen[name][0]]
        m, _ = evaluate(kind, obj, chosen[name][1], g["reviewers"], g["truth"], g["ring_of"], g["role"])
        rows.append({"method": name, "p_cover": g["pc"], "camouflage": g["camo"], "ring_size": g["ring"], **m})
by = pd.DataFrame(rows)
piv = by[by.method == served].pivot_table(index=["ring_size", "p_cover"], columns="camouflage", values="f1").round(2)
print(f"\n   {served}: reviewer F1 by difficulty (p_cover = share of the ring's target products each member reviews; camouflage = extra random products per member)")
print(piv.to_string())
pivd = by[by.method == DEGREE].pivot_table(index=["ring_size", "p_cover"], columns="camouflage", values="f1").round(2)
print(f"\n   {DEGREE}: same table")
print(pivd.to_string())
by.groupby(["method", "ring_size", "p_cover", "camouflage"]).mean(numeric_only=True).round(3).to_csv(DOCS / "graph_benchmark_by_setting.csv")

# --- paired bootstrap over test graphs: is the gain real? (difference in reviewer F1, 95% interval)
def f1_per_graph(name):
    return np.array([evaluate(*g["res"][name][chosen[name][0]], chosen[name][1], g["reviewers"], g["truth"], g["ring_of"], g["role"])[0]["f1"]
                     for g in test])


rngb = np.random.default_rng(42)
f1s = {n: f1_per_graph(n) for n in (served, DEGREE, "Louvain (no IDF, shared count)", "Co-review neighbours (no community detection)")}
idx = [rngb.integers(0, len(test), len(test)) for _ in range(2000)]
print("\n   Paired bootstrap over the test graphs (difference in mean reviewer F1, 95% interval):")
for other in (DEGREE, "Co-review neighbours (no community detection)", "Louvain (no IDF, shared count)"):
    diffs = [(f1s[served][i] - f1s[other][i]).mean() for i in idx]
    lo_, hi_ = np.percentile(diffs, [2.5, 97.5])
    print(f"     {served} minus {other}: {np.mean(f1s[served] - f1s[other]):+.3f} ({lo_:+.3f} to {hi_:+.3f})")

# --- false positives by type
fp = defaultdict(int)
for g in test:
    kind, obj = g["res"][served][ms_s]
    _, f = evaluate(kind, obj, tau, g["reviewers"], g["truth"], g["ring_of"], g["role"])
    for k, v in f.items():
        fp[k] += v
n_g = len(test)
print(f"\n   Wrongly flagged by {served}, summed over {n_g} test graphs (reviewers per graph: 1500 genuine, 45 power users, ~28 in friend groups):")
for k, tot in (("genuine", 1500 * n_g), ("power user", 45 * n_g), ("friend group", sum(r == "friend group" for r in g0["role"].values()) * n_g)):
    print(f"     {k:13s} {fp.get(k, 0):5d} (of about {tot})")

# --- catalogue-size sensitivity (parameters tuned at 300 products)
print("\n   Sensitivity to catalogue size (mid difficulty: p_cover 0.7, camouflage 2, mixed ring sizes; parameters from the 300-product validation):")
srows = []
for npd, gs in sens.items():
    row = {"products": npd}
    for name in (DEGREE, "Co-review neighbours (no community detection)", served):
        row[name[:22]] = round(mean_metrics(gs, name, *chosen[name])["f1"], 3)
    row["avg links in co-review graph (min_shared 2)"] = int(np.mean([sum(len(c) for c, _ in g["res"]["Louvain (IDF)"][2][1]) for g in gs]))
    srows.append(row)
stab = pd.DataFrame(srows).set_index("products")
print(stab.to_string())
stab.to_csv(DOCS / "graph_benchmark_catalogue_size.csv")

# ================================================================== 3. chosen method on the REAL graph
print("\n3) Chosen method on the REAL Daraz graph (graph_real_communities.csv lists the looser min_shared=2 communities):")
real_edges = list(zip(d["reviewer_hash"], d["pid"]))
for ms_try in sorted({ms_s, 2}, reverse=True):
    for idf in (idf_s, False):
        comms, *_ = GA.scored_communities(real_edges, algo, idf, ms_try, 3)
        print(f"   min_shared={ms_try}{' (chosen)' if ms_try == ms_s else ' (looser than chosen)'}, "
              f"{'with' if idf else 'WITHOUT'} popularity weighting: {len(comms)} communities of 3+ reviewers; "
              f"scores {sorted([round(s_, 2) for _, s_ in comms], reverse=True)}; flagged at tau={tau}: {sum(s_ >= tau for _, s_ in comms)}")
comms_loose, by_rev_l, by_prod_l, _ = GA.scored_communities(real_edges, algo, idf_s, 2, 3)
for c, s_ in sorted(comms_loose, key=lambda t: -t[1]):
    sub = d[d["reviewer_hash"].isin(c)]
    sp = GA.shared_products(c, by_rev_l)
    print(f"   looser setting, community of {len(c)}: score {s_:.2f}; shared products (id, members, reviewers of product) "
          f"{[(p_, n_, len(by_prod_l[p_])) for p_, n_ in sp]}; labels of their reviews {sub['label'].value_counts().to_dict()}")
comms, by_rev_r, by_prod_r, g_r = GA.scored_communities(real_edges, algo, idf_s, 2, 3)  # looser setting, to inspect
real_rows = []
for c, s in sorted(comms, key=lambda t: -t[1]):
    sub = d[d["reviewer_hash"].isin(c)]
    labs = sub["label"].value_counts().to_dict()
    sp = GA.shared_products(c, by_rev_r)
    real_rows.append({"members": len(c), "score": round(s, 3), "flagged_at_tau": s >= tau,
                      "shared_products": ";".join(f"{p}(x{n})" for p, n in sp),
                      "popularity_of_shared": ";".join(str(len(by_prod_r[p])) for p, _ in sp),
                      "labels_of_their_reviews": str(labs)})
pd.DataFrame(real_rows).to_csv(DOCS / "graph_real_communities.csv", index=False)

# ================================================================== 4. figures, saved parameters
role_col = {"ring": "crimson", "power user": "royalblue", "friend group": "darkorange", "genuine": "lightgray"}
g = test[[i for i, x in enumerate(test) if x["pc"] == 0.7 and x["camo"] == 2 and x["ring"] == "large 8-15"][0]]
comms_ex, *_ = GA.scored_communities(g["edges"], algo, idf_s, ms_s, 3)
G_ex = GA.coreview_graph(*GA.index_edges(g["edges"]), ms_s, idf_s)
flag_ex = set().union(*[c for c, s in comms_ex if s >= tau]) if comms_ex else set()
fig, ax = plt.subplots(figsize=(7.5, 6))
pos = nx.spring_layout(G_ex, seed=3, weight="weight", k=0.35)
nx.draw_networkx_edges(G_ex, pos, alpha=0.25, width=0.6, ax=ax)
nx.draw_networkx_nodes(G_ex, pos, node_size=[55 if n in flag_ex else 30 for n in G_ex], ax=ax,
                       node_color=[role_col[g["role"][n]] for n in G_ex],
                       edgecolors=["black" if n in flag_ex else "none" for n in G_ex], linewidths=1.4)
for k, c in role_col.items():
    ax.scatter([], [], c=c, label=k)
ax.scatter([], [], facecolors="none", edgecolors="black", label="flagged by detector")
ax.legend(fontsize=8, loc="lower left"); ax.set_axis_off()
ax.set_title(f"Synthetic co-review graph, {PRIMARY_P} products ({served}); rings 70% coordinated, camouflage 2", fontsize=9)
plt.tight_layout(); plt.savefig(FIG / "graph_example_detection.png", dpi=150); plt.close()

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, name in zip(axes, (served, DEGREE)):
    sub = by[by.method == name].groupby(["p_cover", "camouflage"]).f1.mean().unstack()
    im = ax.imshow(sub.values, vmin=0, vmax=1, cmap="viridis", origin="lower")
    ax.set_xticks(range(len(sub.columns))); ax.set_xticklabels(sub.columns); ax.set_yticks(range(len(sub.index))); ax.set_yticklabels(sub.index)
    for i in range(sub.shape[0]):
        for j in range(sub.shape[1]):
            ax.text(j, i, f"{sub.values[i, j]:.2f}", ha="center", va="center", color="w", fontsize=9)
    ax.set_title(name, fontsize=9); ax.set_xlabel("camouflage (extra products per member)")
axes[0].set_ylabel("p_cover (ring coordination)")
plt.tight_layout(); plt.savefig(FIG / "graph_f1_by_difficulty.png", dpi=150); plt.close()

if g_real.number_of_nodes():
    sus = d.groupby("reviewer_hash")["label"].apply(lambda s: (s == "suspicious").mean())
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    pr = nx.spring_layout(g_real, seed=2)
    nx.draw_networkx_edges(g_real, pr, width=[1 + 2 * g_real[a][b]["weight"] for a, b in g_real.edges], alpha=0.5, ax=ax)
    nx.draw_networkx_nodes(g_real, pr, node_color=[sus.get(n, 0) for n in g_real], cmap="Reds", vmin=0, vmax=1, node_size=160,
                           edgecolors="black", ax=ax)
    ax.set_title("Real Daraz co-review graph (2+ shared products)\nnode colour = share of the account's reviews labeled suspicious", fontsize=9)
    ax.set_axis_off(); plt.tight_layout(); plt.savefig(FIG / "graph_real.png", dpi=150); plt.close()

OUT_PARAMS.write_text(json.dumps({**GA.DEFAULTS, "method": algo, "idf": idf_s, "min_shared": ms_s, "min_community": 3, "tau": tau,
                                  "selected_on": "synthetic validation graphs, 300 products (F1)", "test_f1_synthetic": float(ttab.loc[served, "f1"])}, indent=2))
print(f"\nSaved {OUT_PARAMS.relative_to(ROOT)}; tables docs/graph_*.csv; figures docs/figures/graph_*.png ({time.time() - t0:.0f}s)")
