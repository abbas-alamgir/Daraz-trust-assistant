"""Piece 4 (deployable part): train the review model that the API serves.

Why not the Kaggle model?  It scored ROC-AUC 0.58 on Daraz (see docs/review_models_transfer.csv), while rule
signals trained on our hand-labeled Daraz reviews reach about 0.77. So the API serves a small Logistic
Regression on the signals in backend/app/services/review_features.py.

Evaluation = leave-one-product-out on the labeled Daraz reviews (genuine vs suspicious; 'unsure' excluded
from training but kept when computing similarity/timing inside each product). Uses only data/raw, so it runs
without the Kaggle file.   Run from the project root:   python ml/save_review_model.py
"""
import sys
for _stream in (sys.stdout, sys.stderr):  # Windows consoles use cp1252: never crash on emoji in printed review text
    try:
        _stream.reconfigure(errors="replace")
    except Exception:
        pass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.app.services.review_features import FEATURES, extract_features  # noqa: E402

RAW = ROOT / "data" / "raw" / "daraz_reviews_final_merged_labeled.csv"
OUT = ROOT / "backend" / "app" / "models" / "review_model.joblib"
SEED, THRESHOLD = 42, 0.5

if not RAW.exists():
    raise SystemExit(f"Put the labeled Daraz CSV at {RAW}")
df = pd.read_csv(RAW, encoding="utf-8-sig")
df["review_text"] = df["review_text"].fillna("").astype(str)
df["product_id"] = pd.factorize(df["product_title"])[0]
exact = pd.to_datetime(df["review_date"].astype(str), format="%d %b %Y", errors="coerce")
df["_date"] = [d.date() if pd.notna(d) else None for d in exact]  # relative dates ("4 weeks ago") = unknown

parts = []
for pid, g in df.groupby("product_id", sort=False):
    f = extract_features(g["review_text"].tolist(), g["rating"].tolist(), g["_date"].tolist())
    f.index = g.index
    parts.append(f)
feat = pd.concat(parts).loc[df.index]

lab = df["label"].isin(["genuine", "suspicious"])
X, y = feat.loc[lab, FEATURES].values, (df.loc[lab, "label"] == "suspicious").values.astype(int)
groups = df.loc[lab, "product_id"].values
print(f"Labeled reviews: {len(y)} ({y.sum()} suspicious) in {len(set(groups))} products")


def make():
    return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))


oof = cross_val_predict(make(), X, y, groups=groups, cv=LeaveOneGroupOut(), method="predict_proba")[:, 1]
rng = np.random.default_rng(SEED)
boot = [roc_auc_score(y[i], oof[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(1000))
        if 0 < y[i].sum() < len(y)]
lo, hi = np.percentile(boot, [2.5, 97.5])


five = df.loc[lab, "rating"].values == 5  # every suspicious review in our sample is 5-star (see docs/notes_weak_supervision.md)


def auc5(s):
    return roc_auc_score(y[five], s[five]) if 0 < y[five].sum() < five.sum() and len(set(s[five])) > 1 else 0.5


def row(name, s, thr):
    p = (s >= thr).astype(int)
    return {"model": name, "roc_auc": roc_auc_score(y, s), "roc_auc_5star_only": auc5(s),
            "pr_auc": average_precision_score(y, s),
            "precision": precision_score(y, p, zero_division=0), "recall": recall_score(y, p), "f1": f1_score(y, p)}


sim_only = feat.loc[lab, "max_sim_same"].values
length_only = -feat.loc[lab, "n_words_log"].values
rows = [row("Majority class", np.zeros(len(y)), 0.5),
        row("Single rule: 5 stars = suspicious (sample artifact)", df.loc[lab, "rating"].values == 5, 0.5),
        row("Single rule: shorter review = more suspicious", length_only, np.median(length_only)),
        row("Single rule: near-duplicate similarity (threshold 0.5)", sim_only, 0.5),
        row("Signals + Logistic Regression (served by API)", oof, THRESHOLD)]
table = pd.DataFrame(rows).set_index("model").round(3)
print("\nLeave-one-product-out results:")
print(table.to_string())
print("  The sample holds only 1-, 2- and 5-star reviews and every suspicious one is 5-star, so the 5-star rule looks strong on\n"
      "  all 200; compare models on the 5-star-only column. Even there a length-only rule is about as good (small sample).")
print(f"\nAUC 95% bootstrap CI for the served model: {lo:.2f}-{hi:.2f}  (wide: only {y.sum()} suspicious reviews)")
table.to_csv(ROOT / "docs" / "review_deployable_results.csv")

model = make().fit(X, y)
coef = dict(zip(FEATURES, model[-1].coef_[0].round(3)))
print("\nStandardized coefficients (positive = raises suspicion):")
for k, v in sorted(coef.items(), key=lambda kv: -abs(kv[1])):
    print(f"  {k:16s} {v:+.3f}")

OUT.parent.mkdir(parents=True, exist_ok=True)
joblib.dump({
    "model": model, "feature_names": FEATURES, "threshold": THRESHOLD,
    "model_name": "Signals + Logistic Regression", "model_version": "1.0-daraz-signals",
    "n_train": int(len(y)), "n_suspicious": int(y.sum()), "lopo_roc_auc": round(float(roc_auc_score(y, oof)), 3),
    "lopo_auc_ci95": [round(float(lo), 2), round(float(hi), 2)],
    "false_alarm_rate": round(float(((oof >= THRESHOLD) & (y == 0)).sum() / (y == 0).sum()), 3),  # share of genuine reviews flagged
    "lopo_auc_5star": round(float(auc5(oof)), 3), "length_only_auc_5star": round(float(auc5(length_only)), 3),
    "training_note": "Trained on hand-labeled Daraz reviews (labels follow rules A-F, so partly circular).",
}, OUT)
print(f"\nSaved {OUT.relative_to(ROOT)}")
