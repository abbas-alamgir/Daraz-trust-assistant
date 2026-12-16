"""Piece 9 (explainability): do SHAP and LIME agree with the explanations the API gives, and are they faithful?

The API explains each module in plain words using cheap methods (seller: hide one feature; product: show one feature
group alone; review: coefficients). This script checks those against SHAP and LIME and against ground truth where we have
it (the synthetic generators know why a listing is anomalous). Four checks:
  1. SELLER (Random Forest): SHAP vs the API's hide-one-feature explanation; additivity of SHAP; deletion test (do the
     features an explanation names actually move the prediction when removed?).
  2. PRODUCT (Isolation Forest): SHAP grouped by feature group vs the API's "group alone" explanation, and which
     one names a feature group that the generator really used to make the listing anomalous.
  3. REVIEW signals (Logistic Regression): LIME vs the exact linear contributions, and LIME's stability across random seeds.
  4. REVIEW text: LIME word-level examples (illustrative only; word model trained on 200 reviews).
Run from the project root, after the pipeline and models:   python ml/explain_models.py
"""
import re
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
import shap
from lime.lime_tabular import LimeTabularExplainer
from lime.lime_text import LimeTextExplainer
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.app.services import product_detectors  # noqa: E402,F401  (needed to unpickle the product model)
from backend.app.services.review_features import FEATURES as REVIEW_FEATURES, extract_features  # noqa: E402

warnings.filterwarnings("ignore")
rng = np.random.default_rng(42)
MODELS, DOCS, FIG, PROC = ROOT / "backend" / "app" / "models", ROOT / "docs", ROOT / "docs" / "figures", ROOT / "data" / "processed"
FIG.mkdir(parents=True, exist_ok=True)


def class1(sv):
    """SHAP returns a list per class or an (n, features, classes) array depending on the version."""
    return sv[1] if isinstance(sv, list) else (sv[:, :, 1] if sv.ndim == 3 else sv)


# ================================================================== 1. SELLER: SHAP vs hide-one-feature
art = joblib.load(MODELS / "seller_model_deployable.joblib")
pipe, names, thr = art["model"], art["feature_names"], art["threshold"]
sel = pd.read_csv(PROC / "sellers_split.csv")
test = sel[sel["split"] == "test"].reset_index(drop=True)
X = test[names]
Xi = pipe.named_steps["imp"].transform(X)
clf = pipe.named_steps["clf"]
prob = pipe.predict_proba(X)[:, 1]
tx = shap.TreeExplainer(clf)
S = class1(tx.shap_values(Xi))
base_value = float(np.ravel(tx.expected_value)[-1])
add_err = np.abs(S.sum(1) + base_value - prob)
print(f"1) SELLER (Random Forest, {len(test)} test sellers, {int((prob >= thr).sum())} flagged at the model's threshold)")
print(f"   SHAP additivity: base + sum(SHAP) equals the predicted probability (max error {add_err.max():.1e})")

O = np.zeros_like(S)  # the API's explanation: hide one feature (median imputer fills it), see how the score moves
for j, f in enumerate(names):
    hidden = X.copy()
    hidden[f] = np.nan
    O[:, j] = prob - pipe.predict_proba(hidden)[:, 1]

flag = prob >= thr
rho = np.array([spearmanr(S[i], O[i])[0] for i in np.where(flag)[0]])
top1 = np.mean([np.argmax(S[i]) == np.argmax(O[i]) for i in np.where(flag)[0]])
top3 = np.mean([len(set(np.argsort(-S[i])[:3]) & set(np.argsort(-O[i])[:3])) / 3 for i in np.where(flag)[0]])
print(f"   SHAP vs the API's hide-one-feature explanation on flagged sellers: Spearman {np.nanmean(rho):.2f} (median {np.nanmedian(rho):.2f}), "
      f"same top feature {top1:.0%}, top-3 overlap {top3:.0%}")
glob = pd.DataFrame({"mean_abs_SHAP": np.abs(S).mean(0), "mean_abs_hide_one": np.abs(O).mean(0),
                     "impurity_importance": clf.feature_importances_}, index=names).sort_values("mean_abs_SHAP", ascending=False)
print("   Global importance (all test sellers):")
print(glob.round(3).to_string())

# deletion test: replace the k features an explanation names as most RAISING the score by the training median
med = pipe.named_steps["imp"].statistics_
rows = []
fi = np.where(flag)[0]
for k in (1, 2, 3, 4):
    out = {"k": k}
    for name, M in (("SHAP", S), ("hide-one-feature (API)", O)):
        Xd = Xi[fi].copy()
        for r, i in enumerate(fi):
            for j in np.argsort(-M[i])[:k]:
                Xd[r, j] = med[j]
        out[name] = (prob[fi] - clf.predict_proba(Xd)[:, 1]).mean()
    Xd = Xi[fi].copy()
    for r in range(len(fi)):
        for j in rng.choice(len(names), k, replace=False):
            Xd[r, j] = med[j]
    out["random features"] = (prob[fi] - clf.predict_proba(Xd)[:, 1]).mean()
    rows.append(out)
dele = pd.DataFrame(rows).set_index("k").round(3)
print("   Deletion test: mean DROP in the suspiciousness score when the k most-raising features are replaced by typical values")
print("   (a faithful explanation drops the score more than random features do):")
print(dele.to_string())
pd.DataFrame({"flagged_sellers": [len(fi)], "spearman_mean": [np.nanmean(rho)], "top1_agree": [top1], "top3_overlap": [top3]}).round(3).to_csv(DOCS / "explain_seller_agreement.csv", index=False)
dele.to_csv(DOCS / "explain_seller_deletion.csv")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
glob[["mean_abs_SHAP", "mean_abs_hide_one"]].plot.barh(ax=ax[0]); ax[0].invert_yaxis(); ax[0].set_title("Seller: global importance"); ax[0].set_xlabel("mean |effect on score|")
dele.plot(ax=ax[1], marker="o"); ax[1].set_title("Seller deletion test (flagged sellers)"); ax[1].set_ylabel("mean score drop"); ax[1].set_xlabel("k features replaced"); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig(FIG / "explain_seller.png", dpi=150); plt.close()

# ================================================================== 2. PRODUCT: SHAP by feature group vs "group alone"
pa = joblib.load(MODELS / "product_model.joblib")
scorer, pnames = pa["model"], pa["feature_names"]
pf = pd.read_csv(PROC / "product_features.csv")
pt = pf[pf["split"] == "test"].reset_index(drop=True)
PX = pt[pnames].values
Z = scorer.sc.transform(scorer.imp.transform(PX))
iso = scorer.det.m
raw = scorer.score(PX)
flagp = raw >= pa["threshold"]
ex = shap.TreeExplainer(iso)
SP = ex.shap_values(Z)
total = SP.sum(1) + float(np.ravel(ex.expected_value)[0])
sign = 1 if np.corrcoef(total, iso.score_samples(Z))[0, 1] > 0 else -1
SP = -SP if np.corrcoef(total, raw)[0, 1] < 0 else SP  # make positive = more anomalous
print(f"\n2) PRODUCT (Isolation Forest, {len(pt)} test listings, {int(flagp.sum())} flagged): SHAP total vs anomaly score correlation "
      f"{abs(np.corrcoef(total, raw)[0, 1]):.3f}")
GROUPS = {"price": ["log_rel_price", "robust_z"], "specs+description": ["spec_count", "log_desc_len", "repeat_ratio"],
          "images": ["n_images"], "claimed discount": ["discount_pct"]}
gidx = {g: [pnames.index(c) for c in cols] for g, cols in GROUPS.items()}
shap_group = pd.DataFrame({g: SP[:, ix].sum(1) for g, ix in gidx.items()})
ref = np.sort(pa["reference_scores"])
alone = {}
for g, ix in gidx.items():  # the API's explanation: only this group differs from a typical listing
    M = np.full_like(PX, np.nan, dtype=float)
    M[:, ix] = PX[:, ix]
    alone[g] = np.searchsorted(ref, scorer.score(M)) / len(ref)
alone = pd.DataFrame(alone)
truth = {"fake_low_price": {"price", "claimed discount", "specs+description"}, "misleading_description": {"specs+description"}}
res = []
for kind, ok in truth.items():
    m = flagp & (pt["kind"].values == kind)
    res.append({"kind": kind, "flagged": int(m.sum()),
                "SHAP top group is a true cause": np.mean([shap_group.iloc[i].idxmax() in ok for i in np.where(m)[0]]),
                "API 'group alone' top group is a true cause": np.mean([alone.iloc[i].idxmax() in ok for i in np.where(m)[0]]),
                "both name the same top group": np.mean([shap_group.iloc[i].idxmax() == alone.iloc[i].idxmax() for i in np.where(m)[0]])})
prod = pd.DataFrame(res).set_index("kind").round(3)
print("   Does the explanation name a feature group the generator really used to make the listing anomalous?")
print(prod.to_string())
rho_p = [spearmanr(shap_group.iloc[i], alone.iloc[i])[0] for i in np.where(flagp)[0]]
print(f"   Rank agreement of the two group explanations on flagged listings: Spearman {np.nanmean(rho_p):.2f}")
prod.to_csv(DOCS / "explain_product_groups.csv")

# ================================================================== 3. REVIEW signals: LIME vs exact linear contributions
d = pd.read_csv(ROOT / "data" / "raw" / "daraz_reviews_final_merged_labeled.csv", encoding="utf-8-sig")
d["review_text"] = d["review_text"].fillna("").astype(str)
d["pid"] = pd.factorize(d["product_title"])[0]
ex_dates = pd.to_datetime(d["review_date"].astype(str), format="%d %b %Y", errors="coerce")
d["_d"] = [x.date() if pd.notna(x) else None for x in ex_dates]
parts = []
for _, g in d.groupby("pid", sort=False):
    f = extract_features(g["review_text"].tolist(), g["rating"].tolist(), g["_d"].tolist())
    f.index = g.index
    parts.append(f)
F = pd.concat(parts).loc[d.index]
lab = d["label"].isin(["genuine", "suspicious"]).values
y = (d.loc[lab, "label"] == "suspicious").values.astype(int)
XR = F.loc[lab, REVIEW_FEATURES].values
ra = joblib.load(MODELS / "review_model.joblib")
rm = ra["model"]
coef = rm[-1].coef_[0]
Zr = rm[0].transform(XR)
exact = Zr * coef  # exact contribution of each feature to the log-odds relative to an average review
lime_t = LimeTabularExplainer(XR, feature_names=REVIEW_FEATURES, class_names=["genuine", "suspicious"], discretize_continuous=False, random_state=1)
idx = np.where(rm.predict_proba(XR)[:, 1] >= ra["threshold"])[0][:40]  # flagged reviews


def lime_contrib(i, seed):
    e = LimeTabularExplainer(XR, feature_names=REVIEW_FEATURES, class_names=["genuine", "suspicious"], discretize_continuous=False, random_state=seed)
    w = dict(e.explain_instance(XR[i], rm.predict_proba, num_features=len(REVIEW_FEATURES), num_samples=1500).as_list())
    return np.array([w[f] for f in REVIEW_FEATURES]) * Zr[i]


rho_l, top_same, stab = [], [], []
for i in idx:
    c1, c2 = lime_contrib(i, 1), lime_contrib(i, 2)
    rho_l.append(spearmanr(c1, exact[i])[0])
    top_same.append(np.argmax(c1) == np.argmax(exact[i]))
    stab.append(np.argmax(c1) == np.argmax(c2))
print(f"\n3) REVIEW signals (Logistic Regression), {len(idx)} flagged reviews: LIME vs exact linear contributions: Spearman "
      f"{np.nanmean(rho_l):.2f}, same top feature {np.mean(top_same):.0%}; LIME stability (same top feature with two random seeds) {np.mean(stab):.0%}")
pd.DataFrame({"flagged_reviews": [len(idx)], "spearman_mean": [np.nanmean(rho_l)], "top1_agree_exact": [np.mean(top_same)],
              "lime_seed_stability": [np.mean(stab)]}).round(3).to_csv(DOCS / "explain_review_lime.csv", index=False)

# ================================================================== 4. REVIEW text: LIME word-level (illustrative)
texts = d.loc[lab, "review_text"].values
groups = d.loc[lab, "pid"].values
wp = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), LogisticRegression(class_weight="balanced", max_iter=2000))
oof = cross_val_predict(wp, texts, y, groups=groups, cv=LeaveOneGroupOut(), method="predict_proba")[:, 1]
five = d.loc[lab, "rating"].values == 5
print(f"\n4) REVIEW text (word TF-IDF + Logistic Regression, leave-one-product-out): ROC-AUC {roc_auc_score(y, oof):.2f}, "
      f"5-star-only {roc_auc_score(y[five], oof[five]):.2f}  -> weak model: examples below are ILLUSTRATIVE of the method, not findings.")
wp.fit(texts, y)
lt = LimeTextExplainer(class_names=["genuine", "suspicious"], random_state=1)
pick = list(np.argsort(-oof)[:4]) + list(np.argsort(oof)[:2])
rows = []
for i in pick:
    e = lt.explain_instance(texts[i], wp.predict_proba, num_features=5, num_samples=800)
    words = ", ".join(f"{w} ({v:+.2f})" for w, v in e.as_list())
    rows.append({"true_label": "suspicious" if y[i] else "genuine", "score": round(float(oof[i]), 2), "text": re.sub(r"\s+", " ", texts[i])[:90], "lime_words": words})
tex = pd.DataFrame(rows)
for r in rows:
    print(f"   [{r['true_label']:10s} score {r['score']:.2f}] {r['text'][:60]!r} -> {r['lime_words']}")
tex.to_csv(DOCS / "explain_review_text_examples.csv", index=False)
print("\nTables docs/explain_*.csv, figure docs/figures/explain_seller.png")
