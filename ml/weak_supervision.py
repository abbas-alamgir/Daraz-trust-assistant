"""Piece 7: weak supervision for the review module (rule-based labels, self-training, label propagation).

Question: with only ~200 human-labeled Daraz reviews (+108 'unsure' ones), do labeling functions, self-training or
label propagation help, compared with plain supervised learning?

Protocol (declared before looking at results)
  * Leave-one-product-out (LOPO): the held-out product's labeled reviews are never used for training or tuning.
  * Unlabeled pool = the 108 'unsure' reviews (a hard, ambiguous pool; real unlabeled data would be easier).
  * Primary metric: ROC-AUC on the 5-STAR-ONLY subset (75 genuine, 40 suspicious). Why: our sample holds only 1-, 2- and
    5-star reviews and every suspicious review is 5-star, so "5 stars" alone already gives AUC 0.77 on all 200. Results on
    all 200 are shown too, next to the trivial baselines (rating only, review length only).
  * Uncertainty: bootstrap over PRODUCTS (reviews of a product are not independent), paired when comparing methods.
  * Labeling-function thresholds were fixed from the guide before looking at human labels (ml/labeling_functions.py).
  * Human labels were made with the same signals the LFs implement, so LF agreement is partly circular.
Expectation stated in advance: small or no gain at full labels; any benefit should show only when labels are scarce.

Views: S = the 8 signal features served by the API (Logistic Regression); T = text only (character TF-IDF + LR).
Methods: sup (human labels only), weak_only (no human labels at all: LF weak labels), sup+weak, self-training,
label spreading (kNN graph, transductive).    Run from the project root:   python ml/weak_supervision.py
"""
import sys
for _stream in (sys.stdout, sys.stderr):  # Windows consoles use cp1252: never crash on emoji in printed review text
    try:
        _stream.reconfigure(errors="replace")
    except Exception:
        pass
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.semi_supervised import LabelSpreading, SelfTrainingClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "ml"))
import labeling_functions as LF  # noqa: E402
from backend.app.services.review_features import FEATURES  # noqa: E402

warnings.filterwarnings("ignore")
SEED = 42
DOCS, FIG = ROOT / "docs", ROOT / "docs" / "figures"
RAW = ROOT / "data" / "raw" / "daraz_reviews_final_merged_labeled.csv"
FIG.mkdir(parents=True, exist_ok=True)
t0 = time.time()

# ------------------------------------------------------------------ data
df = pd.read_csv(RAW, encoding="utf-8-sig")
df["review_text"] = df["review_text"].fillna("").astype(str)
ctx = LF.build_context(df)
hum = df["label"].map({"genuine": 0, "suspicious": 1}).fillna(-1).astype(int).values  # -1 = unsure (unlabeled)
pid = pd.factorize(df["product_title"])[0]
five = (df["rating"].values == 5)
lab = hum >= 0
Xsig = ctx[FEATURES].values
texts = df["review_text"].values
n = len(df)
print(f"{n} reviews: {int((hum == 0).sum())} genuine, {int((hum == 1).sum())} suspicious, {int((hum == -1).sum())} unsure; "
      f"{len(set(pid))} products")


def auc(y, s):
    return roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan


# ------------------------------------------------------------------ 1. labeling-function analysis
V_all = LF.apply_lfs(ctx, include_shortcuts=True)
V = LF.apply_lfs(ctx)  # main label model: without the rating shortcut
rows = []
for c in V_all.columns:
    v = V_all[c].values
    fired = v != -1
    pol = int(v[fired][0]) if fired.any() else -1
    others = V_all.drop(columns=[c]).values
    conflict = fired & (((others == 1).any(1) & (pol == 0)) | ((others == 0).any(1) & (pol == 1)))
    rows.append({"LF": c, "votes": "suspicious" if pol == 1 else "genuine",
                 "coverage_all": fired.mean(), "fired_on_labeled": int((fired & lab).sum()),
                 "fired_on_unsure": int((fired & ~lab).sum()),
                 "agrees_with_human": (hum[fired & lab] == pol).mean() if (fired & lab).any() else np.nan,
                 "conflict_rate": conflict[fired].mean() if fired.any() else np.nan})
lf_table = pd.DataFrame(rows).set_index("LF").round(3)
print("\n1) Labeling functions (agreement is partly circular: humans used the same signals):")
print(lf_table.to_string())
print(f"   base rate of suspicious among labeled reviews: {hum[lab].mean():.2f} - an LF voting 'suspicious' must beat that.")
lf_table.to_csv(DOCS / "weak_supervision_lf_table.csv")

# ------------------------------------------------------------------ 2. label models vs human labels
rule = LF.guide_rule(V)
vs = LF.vote_score(V)
q_em, pi, th1, th0 = LF.em_label_model(V)
q_em_sc, *_ = LF.em_label_model(V_all)  # same model WITH the rating shortcut LF, to show the inflation
weak_rule = rule.copy()
# First attempt used fixed cut-offs 0.7 / 0.3: the posterior ranks well but is never above 0.7, so every review became
# "genuine" (useless). Replacement, still without human labels: label as suspicious the top share given by the EM's OWN
# estimated class prior, as genuine the bottom half, and abstain in between.
k_top = max(1, int(round(pi * n)))
cut_hi = np.sort(q_em)[::-1][k_top - 1]
weak_em = np.where(q_em >= cut_hi, 1, np.where(q_em <= np.median(q_em), 0, -1))
print(f"   EM estimated class prior: {pi:.2f}")
print(f"   weak labels: guide rule {int((weak_rule == 1).sum())} suspicious / {int((weak_rule == 0).sum())} genuine / {int((weak_rule == -1).sum())} abstain;"
      f" EM {int((weak_em == 1).sum())} / {int((weak_em == 0).sum())} / {int((weak_em == -1).sum())}")


def subset_auc(score, mask):
    return auc(hum[lab & mask], score[lab & mask])


print("\n2) Label models vs the human labels (no human label was used to build any of them):")
print(f"   guide rule covers {(rule[lab] != -1).mean():.0%} of labeled and {(rule[~lab] != -1).mean():.0%} of the 'unsure' reviews")
cov = lab & (rule != -1)
print(f"   where it votes: accuracy {(rule[cov] == hum[cov]).mean():.2f}; suspicious recall "
      f"{((rule == 1) & (hum == 1)).sum() / (hum == 1).sum():.2f}; precision {((rule == 1) & (hum == 1)).sum() / max((rule == 1).sum(), 1):.2f}")
print("   EM label model, learned P(LF votes suspicious | class):")
for j, name in enumerate(V.columns):
    print(f"     {name:26s} if suspicious {th1[j, 1]:.2f}   if genuine {th0[j, 1]:.2f}")
all_m, five_m = np.ones(n, bool), five
base_rows = [
    ("Rating only (5 stars = suspicious)", (df["rating"].values == 5).astype(float)),
    ("Review length only (shorter = more suspicious)", -ctx["n_words_log"].values),
    ("LF vote score (suspicious votes - 0.5 x genuine votes)", vs),
    ("LF label model: EM posterior", q_em),
    ("LF label model: EM posterior WITH rating shortcut LF", q_em_sc),
]
lm = pd.DataFrame([{"scorer": name, "auc_all_200": subset_auc(s, all_m), "auc_5star_only": subset_auc(s, five_m)}
                   for name, s in base_rows]).set_index("scorer").round(3)
print(lm.to_string())
lm.to_csv(DOCS / "weak_supervision_label_models.csv")

# ------------------------------------------------------------------ 3. LOPO experiments
products = sorted(set(pid[lab]))
view_names = {"S": "signals (8 served features)", "T": "text only (char TF-IDF)"}


def lr():
    return LogisticRegression(class_weight="balanced", max_iter=2000)


class Fold:
    """Everything that does not depend on which labels are visible: features for one held-out product."""

    def __init__(self, p):
        self.ho = np.where(pid == p)[0]                     # all reviews of the held-out product
        self.test = self.ho[lab[self.ho]]                   # its labeled reviews = evaluation rows
        self.tr = np.where(pid != p)[0]                     # training universe (labeled + unsure of other products)
        self.feat = {}
        sc = StandardScaler().fit(Xsig[self.tr])
        self.feat["S"] = (sc.transform(Xsig[self.tr]), sc.transform(Xsig[self.test]))
        tv = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True, min_df=2).fit(texts[self.tr])
        self.feat["T"] = (tv.transform(texts[self.tr]), tv.transform(texts[self.test]))
        # dense features of train + held-out reviews for label spreading (transductive, uses no labels)
        both = np.r_[self.tr, self.ho]
        sc2 = StandardScaler().fit(Xsig[both])
        zs = sc2.transform(Xsig[both])
        tv2 = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True, min_df=2).fit(texts[both])
        zt = normalize(TruncatedSVD(30, random_state=SEED).fit_transform(tv2.transform(texts[both])))
        self.graph = {"S": zs, "T": zt}


def predict(fold, view, method, visible, weak):
    """Scores (higher = more suspicious) for fold.test. visible: bool over fold.tr = human label may be used."""
    Xtr, Xte = fold.feat[view]
    y_tr = np.where(visible, hum[fold.tr], -1)
    w_tr = weak[fold.tr]
    need = {"sup": y_tr, "weak_only": w_tr}.get(method)
    if need is not None and len(set(need[need >= 0])) < 2:  # a training set with one class teaches nothing
        return np.full(len(fold.test), 0.5)
    if method == "sup":
        m = lr().fit(Xtr[y_tr >= 0], y_tr[y_tr >= 0])
    elif method == "weak_only":                                   # NO human labels at all
        k = w_tr >= 0
        m = lr().fit(Xtr[k], w_tr[k])
    elif method == "sup+weak":
        k_h, k_w = y_tr >= 0, (y_tr < 0) & (w_tr >= 0)
        idx = np.r_[np.where(k_h)[0], np.where(k_w)[0]]
        y = np.r_[y_tr[k_h], w_tr[k_w]]
        wt = np.r_[np.ones(k_h.sum()), 0.5 * np.ones(k_w.sum())]
        m = lr().fit(Xtr[idx], y, sample_weight=wt)
    elif method in ST_THRESHOLD:
        m = SelfTrainingClassifier(lr(), threshold=ST_THRESHOLD[method], max_iter=10).fit(Xtr, y_tr)
        pseudo.setdefault((view, method), []).append(int((m.labeled_iter_ > 0).sum()))
    elif method == "label spreading":
        z = fold.graph[view]
        y_all = np.r_[y_tr, -np.ones(len(fold.ho), int)]            # held-out product hidden
        ls = LabelSpreading(kernel="knn", n_neighbors=7, alpha=0.2, max_iter=200).fit(z, y_all)
        pos = len(fold.tr) + np.searchsorted(fold.ho, fold.test)
        return np.nan_to_num(ls.label_distributions_[pos, 1], nan=0.5)
    else:
        raise ValueError(method)
    return m.predict_proba(Xte)[:, 1]


print("\nBuilding folds ...", flush=True)
folds = {p: Fold(p) for p in products}
full_visible = {p: lab[f.tr] for p, f in folds.items()}  # every human label of the other products is visible

METHODS = ["sup", "weak_only", "sup+weak", "self-training", "self-training t=0.6", "label spreading"]
ST_THRESHOLD = {"self-training": 0.8, "self-training t=0.6": 0.6}
pseudo = {}  # (view, method) -> pseudo-labels added per fold, full-label runs
WEAKS = {"guide rule": weak_rule, "EM": weak_em}
oof = {}  # (view, method, weaksource) -> score over all rows (NaN where not evaluated)


def run_all(view, method, weak_name):
    s = np.full(n, np.nan)
    for p, f in folds.items():
        s[f.test] = predict(f, view, method, full_visible[p], WEAKS[weak_name])
    return s


for view in view_names:
    for method in METHODS:
        for wn in (WEAKS if method in ("weak_only", "sup+weak") else ["-"]):
            oof[(view, method, wn)] = run_all(view, method, wn if wn != "-" else "guide rule")
print(f"   done in {time.time() - t0:.0f}s", flush=True)
print("   Self-training: unlabeled reviews given a pseudo-label per fold (of ~100 unsure reviews in the pool), mean:")
for (view, method), v in pseudo.items():
    print(f"     view {view}, {method}: {np.mean(v):.1f}")

# bootstrap over products
rng = np.random.default_rng(SEED)
B = 1000
boot_products = [rng.choice(products, len(products)) for _ in range(B)]


def boot_auc(score, mask):
    base = lab & mask
    by_p = {p: np.where(base & (pid == p))[0] for p in products}
    out = []
    for bp in boot_products:
        idx = np.concatenate([by_p[p] for p in bp])
        out.append(auc(hum[idx], score[idx]) if len(idx) else np.nan)
    return np.array(out)


def ci(a):
    a = a[~np.isnan(a)]
    return np.percentile(a, [2.5, 97.5])


rows = []
ref = {}
for (view, method, wn), s in oof.items():
    label = method if wn == "-" else f"{method} [{wn}]"
    a5, aa = subset_auc(s, five_m), subset_auc(s, all_m)
    b5 = boot_auc(s, five_m)
    if method == "sup":
        ref[view] = b5
    rows.append({"view": view, "method": label, "auc_5star_only": a5, "ci5_lo": ci(b5)[0], "ci5_hi": ci(b5)[1],
                 "auc_all_200": aa, "pr_auc_5star": average_precision_score(hum[lab & five_m], s[lab & five_m]),
                 "bootarr": b5})
res = pd.DataFrame(rows)
res["delta_vs_sup"] = [r.auc_5star_only - res[(res.view == r.view) & (res.method == "sup")].auc_5star_only.iloc[0] for r in res.itertuples()]
res["delta_lo"] = [ci(r.bootarr - ref[r.view])[0] for r in res.itertuples()]
res["delta_hi"] = [ci(r.bootarr - ref[r.view])[1] for r in res.itertuples()]
out = res.drop(columns=["bootarr"]).set_index(["view", "method"]).round(3)
print("\n3) Leave-one-product-out results. 5-star-only AUC is the primary metric; delta = change vs supervised, with a")
print("   95% interval from a paired bootstrap over products (an interval containing 0 = no demonstrated change):")
print(out.to_string())
out.to_csv(DOCS / "weak_supervision_results.csv")

# ------------------------------------------------------------------ 4. learning curve (scarce labels)
SIZES, REPEATS = [15, 30, 60, 120], 4
LC_METHODS = ["sup", "sup+weak", "self-training", "label spreading"]
print("\n4) Learning curve: only n human labels per training set; the other labels are hidden (treated as unlabeled).",
      flush=True)


def sample_visible(f, n_lab, r):
    rg = np.random.default_rng(SEED + 1000 * r + n_lab)
    labeled_pos = np.where(lab[f.tr])[0]
    pos, neg = labeled_pos[hum[f.tr][labeled_pos] == 1], labeled_pos[hum[f.tr][labeled_pos] == 0]
    k_pos = min(len(pos), max(3, round(n_lab * 0.2)))
    k_neg = min(len(neg), n_lab - k_pos)
    vis = np.zeros(len(f.tr), bool)
    vis[rg.choice(pos, k_pos, replace=False)] = True
    vis[rg.choice(neg, k_neg, replace=False)] = True
    return vis


lc = []
for view in view_names:
    for n_lab in SIZES:
        for method in LC_METHODS:
            vals5, valsa = [], []
            for r in range(REPEATS):
                s = np.full(n, np.nan)
                for p, f in folds.items():
                    s[f.test] = predict(f, view, method, sample_visible(f, n_lab, r), weak_rule)
                vals5.append(subset_auc(s, five_m)); valsa.append(subset_auc(s, all_m))
            lc.append({"view": view, "labels": n_lab, "method": method, "auc_5star_mean": np.mean(vals5),
                       "auc_5star_sd": np.std(vals5), "auc_all_mean": np.mean(valsa)})
    full = res[res.view == view].set_index("method")
    for method in LC_METHODS:
        key = method if method in full.index else method
        lc.append({"view": view, "labels": 190, "method": method, "auc_5star_mean": full.loc[key, "auc_5star_only"] if key in full.index else np.nan,
                   "auc_5star_sd": 0.0, "auc_all_mean": full.loc[key, "auc_all_200"] if key in full.index else np.nan})
    print(f"   view {view} done ({time.time() - t0:.0f}s)", flush=True)
lcd = pd.DataFrame(lc)
# the full-label sup+weak row uses the guide-rule variant
for view in view_names:
    r = res[(res.view == view) & (res.method == "sup+weak [guide rule]")].iloc[0]
    m = (lcd.view == view) & (lcd.labels == 190) & (lcd.method == "sup+weak")
    lcd.loc[m, ["auc_5star_mean", "auc_all_mean"]] = [r.auc_5star_only, r.auc_all_200]
lcd.round(3).to_csv(DOCS / "weak_supervision_learning_curve.csv", index=False)
pv = lcd.pivot_table(index=["view", "method"], columns="labels", values="auc_5star_mean").round(3)
print("\n   5-star-only ROC-AUC by number of human labels (mean of 4 random draws; 190 = all labels):")
print(pv.to_string())

# ------------------------------------------------------------------ 5. figures
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, view in zip(axes, view_names):
    for method in LC_METHODS:
        d = lcd[(lcd.view == view) & (lcd.method == method)].sort_values("labels")
        ax.plot(d.labels, d.auc_5star_mean, "o-", label=method)
    ax.axhline(subset_auc(-ctx["n_words_log"].values, five_m), color="gray", ls=":", label="length-only baseline")
    ax.axhline(0.5, color="k", lw=0.6)
    ax.set_title(f"View {view}: {view_names[view]}"); ax.set_xlabel("human labels available"); ax.grid(alpha=.3)
axes[0].set_ylabel("ROC-AUC (5-star-only, LOPO)"); axes[0].legend(fontsize=8)
plt.tight_layout(); plt.savefig(FIG / "weak_supervision_learning_curve.png", dpi=150); plt.close()

fig, ax = plt.subplots(figsize=(8, 5))
d = res.sort_values("auc_5star_only")
ax.errorbar(d.auc_5star_only, range(len(d)), xerr=[d.auc_5star_only - d.ci5_lo, d.ci5_hi - d.auc_5star_only], fmt="o", capsize=3)
ax.set_yticks(range(len(d))); ax.set_yticklabels([f"{v}: {m}" for v, m in zip(d.view, d.method)], fontsize=8)
ax.axvline(0.5, color="k", lw=0.6); ax.set_xlabel("ROC-AUC on 5-star-only reviews (95% CI, bootstrap over products)")
ax.set_title("Weak supervision methods (full labels, LOPO)"); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig(FIG / "weak_supervision_results.png", dpi=150); plt.close()

# ------------------------------------------------------------------ 6. decision
best = res[res.method != "sup"].sort_values("delta_vs_sup", ascending=False).iloc[0]
print(f"\nBest change vs supervised: {best.view} / {best.method}: delta {best.delta_vs_sup:+.3f} "
      f"(95% interval {best.delta_lo:+.3f} to {best.delta_hi:+.3f})")
if best.delta_lo > 0 and best.delta_vs_sup >= 0.02:
    print("  -> clear gain: consider adopting it for the served review model.")
else:
    print("  -> no demonstrated gain at full labels: the served review model stays as it is.")
print(f"\nTables in docs/weak_supervision_*.csv, figures in docs/figures/weak_supervision_*.png ({time.time() - t0:.0f}s)")
