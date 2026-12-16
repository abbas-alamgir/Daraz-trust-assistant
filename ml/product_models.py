"""Piece 6: listing (product) anomaly module  (SYNTHETIC data: proof of concept only).

1. Features: price vs comparable listings (leave-one-out inside each comparable group), specs, description,
   images, repeated wording, claimed discount  (backend/app/services/product_features.py, shared with the API).
2. Baselines (non-AI statistical rules): price threshold, robust z-score, IQR fence.
3. Unsupervised detectors fitted WITHOUT labels on the training split: Isolation Forest, LOF, One-Class SVM,
   autoencoder, robust Gaussian (Elliptic Envelope). Labels are used only to tune settings on the validation
   split and to measure results. Two supervised models are shown as a reference for "what labels would buy".
4. Test split used once. Per-kind analysis, ablation (validation), robustness to missing values, bootstrap CI.
5. Saves the best unsupervised detector for the API: backend/app/models/product_model.joblib

Reads data/processed/products_split.csv (made by ml/make_splits.py).   Run from the project root.
The labels are generated from the same features, so high scores are NOT evidence about real Daraz listings.
"""
import itertools
import sys
for _stream in (sys.stdout, sys.stderr):  # Windows consoles use cp1252: never crash on emoji in printed review text
    try:
        _stream.reconfigure(errors="replace")
    except Exception:
        pass
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.app.services.product_detectors import ProductScorer  # noqa: E402
from backend.app.services.product_features import FEATURES, MIN_COMPARABLES, price_features  # noqa: E402

warnings.filterwarnings("ignore")
SEED = 42
SRC = ROOT / "data" / "processed" / "products_split.csv"
FIG, DOCS = ROOT / "docs" / "figures", ROOT / "docs"
OUT_MODEL = ROOT / "backend" / "app" / "models" / "product_model.joblib"
if not SRC.exists():
    raise SystemExit("Run  python ml/make_splits.py  first (it needs data/synthetic from ml/synthetic_products.py).")
FIG.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------- 1. features
df = pd.read_csv(SRC)
rows = []
for gid, g in df.groupby("group_id", sort=False):
    prices = g["price"].values
    for k, idx in enumerate(g.index):
        comps = np.delete(prices, k)  # comparables = the OTHER listings of the group (as the extension would send)
        lrp, z = price_features(prices[k], comps)
        q1, q3 = np.percentile(comps, [25, 75])
        iqr = max(q3 - q1, 0.01 * np.median(comps))
        rows.append((idx, lrp, z, (q1 - prices[k]) / iqr))
f = pd.DataFrame(rows, columns=["i", "log_rel_price", "robust_z", "iqr_score"]).set_index("i").loc[df.index]
df["log_rel_price"], df["robust_z"], df["iqr_score"] = f["log_rel_price"], f["robust_z"], f["iqr_score"]
df["log_desc_len"] = np.log1p(df["description_length"])
df["discount_pct"] = df["claimed_discount_pct"]
df[["product_id", "group_id", "split", "kind", "label"] + FEATURES].to_csv(ROOT / "data" / "processed" / "product_features.csv", index=False)  # reused by ml/explain_models.py
sp = {k: df[df["split"] == k].reset_index(drop=True) for k in ("train", "val", "test")}
y = {k: v["label"].values for k, v in sp.items()}
print("Rows per split:", {k: len(v) for k, v in sp.items()},
      " anomalous share:", {k: round(float(y[k].mean()), 3) for k in sp})
X = {k: v[FEATURES].values for k, v in sp.items()}

GROUPS = {"price": ["log_rel_price", "robust_z"], "specs+description": ["spec_count", "log_desc_len", "repeat_ratio"],
          "images": ["n_images"], "claimed discount": ["discount_pct"]}


# ----------------------------------------------------------------- helpers
def best_threshold(yt, s):
    p, r, t = precision_recall_curve(yt, s)
    f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    return float(t[int(np.argmax(f1))])


def metrics(yt, s, thr):
    pred = s >= thr
    tp, fp = int((pred & (yt == 1)).sum()), int((pred & (yt == 0)).sum())
    fn, tn = int(((~pred) & (yt == 1)).sum()), int(((~pred) & (yt == 0)).sum())
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    order = np.argsort(-s)
    k = int(yt.sum())
    return {"roc_auc": roc_auc_score(yt, s), "pr_auc": average_precision_score(yt, s),
            "precision": prec, "recall": rec, "f1": 2 * prec * rec / max(prec + rec, 1e-12),
            "fpr": fp / max(fp + tn, 1), "p_at_50": float(yt[order[:50]].mean()), "p_at_R": float(yt[order[:k]].mean())}


def fit_scores(kind, params, cols):
    idx = [FEATURES.index(c) for c in cols]
    m = ProductScorer(kind, SEED, **params).fit(X["train"][:, idx])
    return m, {k: m.score(X[k][:, idx]) for k in ("train", "val", "test")}


# ----------------------------------------------------------------- 2. baselines (statistical rules)
scores = {}  # name -> dict(split -> score)
scores["Majority class"] = {k: np.zeros(len(y[k])) for k in sp}
scores["Rule: price below comparables"] = {k: -sp[k]["log_rel_price"].values for k in sp}
scores["Rule: robust z-score (two-sided)"] = {k: sp[k]["robust_z"].abs().values for k in sp}
scores["Rule: IQR fence (low side)"] = {k: sp[k]["iqr_score"].values for k in sp}

# ----------------------------------------------------------------- 3. detectors (unsupervised, tuned on validation)
GRIDS = {
    "iforest": ("Isolation Forest", [dict(max_samples=a, max_features=b) for a, b in itertools.product([64, 128, 256, 512, 1024], [0.6, 1.0])]),
    "lof": ("Local Outlier Factor", [dict(n_neighbors=n) for n in (20, 60, 150, 300, 600, 1000)]),
    "ocsvm": ("One-Class SVM", [dict(nu=a, gamma=b) for a, b in itertools.product([0.05, 0.1, 0.2], ["scale", 0.05, 0.3])]),
    "autoencoder": ("Autoencoder", [dict(hidden_layer_sizes=h, alpha=a) for h, a in
                                    itertools.product([(8, 3, 8), (10, 4, 10), (12, 5, 12)], [1e-4, 1e-2])]),
    "elliptic": ("Robust Gaussian (Elliptic Envelope)", [dict(support_fraction=sf) for sf in (0.8, 0.9, None)]),
}
print("\n1) Tuning unsupervised detectors on the validation split (no labels used for fitting):")
fitted, chosen, tune_rows = {}, {}, []
for kind, (name, grid) in GRIDS.items():
    best = None
    for params in grid:
        m, s = fit_scores(kind, params, FEATURES)
        pr = average_precision_score(y["val"], s["val"])
        tune_rows.append({"detector": name, "params": str(params), "val_pr_auc": round(pr, 4)})
        if best is None or pr > best[0]:
            best = (pr, params, m, s)
    chosen[kind] = best[1]
    fitted[kind] = best[2]
    scores[name] = best[3]
    print(f"   {name:36s} best val PR-AUC {best[0]:.3f}  {best[1]}")
pd.DataFrame(tune_rows).to_csv(DOCS / "product_tuning.csv", index=False)

# supervised reference models (use labels: NOT what the product module serves)
for name, est in [("Reference (supervised): Logistic Regression", LogisticRegression(class_weight="balanced", max_iter=2000)),
                  ("Reference (supervised): Random Forest", RandomForestClassifier(300, class_weight="balanced_subsample",
                                                                                  min_samples_leaf=3, random_state=SEED, n_jobs=-1))]:
    p = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), est).fit(X["train"], y["train"])
    scores[name] = {k: p.predict_proba(X[k])[:, 1] for k in sp}

# ----------------------------------------------------------------- 4. results
thr = {n: best_threshold(y["val"], s["val"]) for n, s in scores.items() if n != "Majority class"}
thr["Majority class"] = 0.5
res = {}
for split in ("val", "test"):
    res[split] = pd.DataFrame([{"model": n, **metrics(y[split], s[split], thr[n])} for n, s in scores.items()]).set_index("model").round(3)
    res[split].to_csv(DOCS / f"product_models_{split}.csv")
print("\n2) Validation results (threshold = best F1 on validation):")
print(res["val"].to_string())
print("\n3) TEST results (used once; threshold chosen on validation):")
print(res["test"].to_string())

# Serving choice. Validation holds only about 50 anomalies, so PR-AUC differences under 0.02 are treated as ties;
# among tied detectors we serve the one that is simplest and cheapest at prediction time.
PREFERENCE = ["iforest", "elliptic", "ocsvm", "lof", "autoencoder"]  # cheapest / simplest first
val_pr = {k: res["val"].loc[GRIDS[k][0], "pr_auc"] for k in GRIDS}
top = max(val_pr.values())
served_kind = next(k for k in PREFERENCE if val_pr[k] >= top - 0.02)
served_name = GRIDS[served_kind][0]
print("\nValidation PR-AUC:", {GRIDS[k][0]: round(float(v), 3) for k, v in val_pr.items()})
print(f"Served detector: {served_name} {chosen[served_kind]}  (within 0.02 of the best = tie, simplest wins)")
lof_rows = pd.DataFrame(tune_rows)
lof_rows = lof_rows[lof_rows["detector"] == "Local Outlier Factor"]
print("LOF validation PR-AUC by neighbours:", {r.params: r.val_pr_auc for r in lof_rows.itertuples()})
print("  -> LOF only works once k exceeds the size of the fake-listing cluster (about 150 training rows): "
      "local-density methods miss anomalies that form their own dense group.")

# bootstrap CI for the served detector on test
rng = np.random.default_rng(SEED)
st = scores[served_name]["test"]
boots = [roc_auc_score(y["test"][i], st[i]) for i in (rng.integers(0, len(st), len(st)) for _ in range(1000)) if 0 < y["test"][i].sum() < len(i)]
lo, hi = np.percentile(boots, [2.5, 97.5])
print(f"Test ROC-AUC of {served_name}: {roc_auc_score(y['test'], st):.3f} (95% bootstrap CI {lo:.3f}-{hi:.3f})")

# ----------------------------------------------------------------- 5. per-kind analysis (test)
print("\n4) Which listings are caught? (served detector, test split, validation threshold)")
t_ = sp["test"].assign(flag=st >= thr[served_name])
per_kind = t_.groupby("kind")["flag"].agg(listings="size", flagged="sum", flag_rate="mean").round(3)
print(per_kind.to_string())
print("   fake_low_price / misleading_description should be flagged; legit_discount (real sale) and normal should not.")
per_kind.to_csv(DOCS / "product_per_kind.csv")

# ----------------------------------------------------------------- 6. ablation (validation) and robustness (test)
print("\n5) Ablation (validation PR-AUC of the served detector when a feature group is removed):")
base = average_precision_score(y["val"], scores[served_name]["val"])
abl = [{"removed": "nothing (all 7 features)", "val_pr_auc": base, "val_roc_auc": roc_auc_score(y["val"], scores[served_name]["val"])}]
for gname, gcols in GROUPS.items():
    keep = [c for c in FEATURES if c not in gcols]
    _, s = fit_scores(served_kind, chosen[served_kind], keep)
    abl.append({"removed": gname, "val_pr_auc": average_precision_score(y["val"], s["val"]), "val_roc_auc": roc_auc_score(y["val"], s["val"])})
abl = pd.DataFrame(abl).set_index("removed").round(3)
abl["change_pr_auc"] = (abl["val_pr_auc"] - base).round(3)
print(abl.to_string())
abl.to_csv(DOCS / "product_ablation.csv")

print("\n6) Robustness: test ROC-AUC when a share of feature values is hidden (mean of 5 repeats):")
rob = {}
for share in (0.0, 0.2, 0.4, 0.6):
    aucs = []
    for rep in range(5 if share else 1):
        r = np.random.default_rng(100 + rep)
        Xm = X["test"].copy()
        Xm[r.random(Xm.shape) < share] = np.nan
        aucs.append(roc_auc_score(y["test"], fitted[served_kind].score(Xm)))
    rob[share] = float(np.mean(aucs))
print("   " + "   ".join(f"{int(k * 100)}% hidden: {v:.3f}" for k, v in rob.items()))

# ----------------------------------------------------------------- 7. figures
plt.figure(figsize=(6.5, 5.5))
for n, s in scores.items():
    if n == "Majority class":
        continue
    fpr, tpr, _ = roc_curve(y["test"], s["test"])
    plt.plot(fpr, tpr, lw=2.2 if n == served_name else 1, ls="--" if n.startswith(("Rule", "Reference")) else "-",
             label=f"{n[:34]} ({roc_auc_score(y['test'], s['test']):.2f})")
plt.plot([0, 1], [0, 1], "k:", lw=0.8)
plt.xlabel("False positive rate"); plt.ylabel("True positive rate"); plt.title("Listing anomaly detectors: ROC (test, synthetic)")
plt.legend(fontsize=6.5, loc="lower right"); plt.tight_layout(); plt.savefig(FIG / "product_models_roc_test.png", dpi=150); plt.close()

fig, ax = plt.subplots(figsize=(7, 4.2))
order = ["normal", "legit_discount", "misleading_description", "fake_low_price"]
ax.boxplot([st[sp["test"]["kind"].values == k] for k in order], showfliers=False)
ax.set_xticklabels([o.replace("_", "\n") for o in order])
ax.axhline(thr[served_name], color="crimson", ls="--", label="decision threshold")
ax.set_ylabel("anomaly score"); ax.set_title(f"{served_name}: score by listing kind (test)"); ax.legend()
plt.tight_layout(); plt.savefig(FIG / "product_score_by_kind.png", dpi=150); plt.close()

plt.figure(figsize=(5.5, 4))
plt.plot([int(k * 100) for k in rob], list(rob.values()), "o-")
plt.xlabel("% of feature values hidden"); plt.ylabel("test ROC-AUC"); plt.ylim(0.4, 1.0); plt.grid(alpha=.3)
plt.title("Robustness to missing values"); plt.tight_layout(); plt.savefig(FIG / "product_robustness.png", dpi=150); plt.close()

# ----------------------------------------------------------------- 8. save the served model
ref = fitted[served_kind]
train_scores = np.sort(scores[served_name]["train"])
Xt = pd.DataFrame(X["train"], columns=FEATURES)
artifact = {
    "model": ref, "feature_names": FEATURES, "threshold": float(thr[served_name]),
    "reference_scores": train_scores.astype(np.float32),  # risk_score = share of training listings scoring lower
    "reference": {c: [float(v) for v in np.nanpercentile(Xt[c], [5, 25, 50, 75, 95])] for c in FEATURES},
    "model_name": served_name, "model_version": "1.0-synthetic", "min_comparables": MIN_COMPARABLES,
    "test_roc_auc": round(float(roc_auc_score(y["test"], st)), 3), "test_auc_ci95": [round(float(lo), 3), round(float(hi), 3)],
    "training_note": "Unsupervised detector fitted on SYNTHETIC listings; threshold chosen on validation (best F1).",
}
joblib.dump(artifact, OUT_MODEL)
print(f"\nSaved {OUT_MODEL.relative_to(ROOT)}; tables in docs/product_*.csv, figures in docs/figures/product_*.png")
