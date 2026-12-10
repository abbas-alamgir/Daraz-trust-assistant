
import re
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, average_precision_score,
                             f1_score, precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "daraz_reviews_final_merged_labeled.csv"
MODEL = ROOT / "ml" / "saved_models" / "review_tfidf_lr.joblib"
FIG = ROOT / "docs" / "figures"
COLLECTION_DATE = None  # e.g. "2026-11-09". None = latest exact date found in the file.
SEED = 42

if not RAW.exists():
    raise SystemExit(f"Put the labeled Daraz CSV at {RAW}")
if not MODEL.exists():
    raise SystemExit("Run  python ml/review_baseline.py  first (it saves the public-data model).")
FIG.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- load + clean
df = pd.read_csv(RAW, encoding="utf-8-sig")
df["review_text"] = df["review_text"].fillna("").astype(str).str.strip()
df["product_id"] = pd.factorize(df["product_title"])[0]

ROMAN = set("""hai hain nahi nahin acha achha accha bohat bahut boht bohot bhi ka ki ke ko se mein
kaam kar karo kia kya zabardast mast behtareen shandar pasand kharab bekar ghatia tha thi aur lekin
magar bilkul wala wali mila mili paisa paise yeh ye woh wo hum mujhe mera meri apni zyada kam sasta
mehnga shukriya""".split())


def language(t):
    if re.search(r"[\u0600-\u06FF]", t):
        return "urdu_script"
    w = re.findall(r"[a-z]+", t.lower())
    hits = sum(x in ROMAN for x in w)
    return "roman_urdu" if (hits >= 2 or hits / max(len(w), 1) >= 0.25) else "english"


df["language"] = df["review_text"].map(language)

# dates: exact ("31 Oct 2026") or relative ("4 weeks ago")
exact = pd.to_datetime(df["review_date"].astype(str), format="%d %b %Y", errors="coerce")
collected = pd.Timestamp(COLLECTION_DATE) if COLLECTION_DATE else exact.max()
print(f"Collection date used for relative dates: {collected.date()}")
UNIT = {"hour": 0, "day": 1, "week": 7, "month": 30, "year": 365}


def to_date(s, ex):
    if pd.notna(ex):
        return ex, "exact"
    m = re.match(r"(\d+)\s+(hour|day|week|month|year)s?\s+ago", str(s).strip(), re.I)
    if m:
        return collected - pd.Timedelta(days=int(m.group(1)) * UNIT[m.group(2).lower()]), "relative"
    return pd.NaT, "missing"


parsed = [to_date(s, e) for s, e in zip(df["review_date"], exact)]
df["date"] = [p[0] for p in parsed]
df["date_kind"] = [p[1] for p in parsed]

print("\nData summary")
print("rows:", len(df), " products:", df["product_id"].nunique())
print(df["label"].value_counts().to_dict())
print(pd.crosstab(df["language"], df["label"]).to_string())
print("date kinds:", df["date_kind"].value_counts().to_dict())

# ---------------------------------------------------------------- signals
# A) near-duplicate wording (character n-grams cope with Roman Urdu spelling variants)
cx = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True).fit_transform(df["review_text"])
sim = (cx @ cx.T).toarray()
np.fill_diagonal(sim, 0)
same = df["product_id"].values[:, None] == df["product_id"].values[None, :]
df["max_sim_same"] = np.where(same, sim, 0).max(axis=1)
df["max_sim_any"] = sim.max(axis=1)

# D) timing: share of the product's other sampled reviews posted on the same (exact) day
df["same_day_share"] = 0.0
for pid, g in df[df["date_kind"] == "exact"].groupby("product_id"):
    n_prod = (df["product_id"] == pid).sum()
    for idx, d in g["date"].items():
        df.loc[idx, "same_day_share"] = ((g["date"] == d).sum() - 1) / max(n_prod - 1, 1)
df["date_known"] = (df["date_kind"] == "exact").astype(int)

# B) rating vs sentiment mismatch (tiny English + Roman Urdu lexicon, simple negation)
POS = set("""good great excellent amazing love loved perfect best nice awesome wonderful fantastic happy
satisfied recommend recommended superb beautiful acha achha accha zabardast mast behtareen shandar
pasand badhiya lajawab khoobsurat""".split())
NEG = set("""bad worst poor broken broke fake waste wasted disappointed disappointing damaged defective
terrible horrible useless scam fraud kharab bekar ghatia toota faltu dhoka galat refund""".split())
NEGATORS = {"not", "no", "never", "nahi", "nahin", "nai", "na", "dont", "don't", "isn't", "wasn't"}


def polarity(text):
    toks = re.findall(r"[a-z']+", text.lower())
    pos = neg = 0
    for i, t in enumerate(toks):
        flip = any(x in NEGATORS for x in toks[max(0, i - 2):i])
        if t in POS:
            neg, pos = (neg + 1, pos) if flip else (neg, pos + 1)
        elif t in NEG:
            pos, neg = (pos + 1, neg) if flip else (pos, neg + 1)
    return pos, neg


pn = df["review_text"].map(polarity)
df["pos_hits"], df["neg_hits"] = [p[0] for p in pn], [p[1] for p in pn]
df["mismatch"] = (((df["rating"] >= 4) & (df["neg_hits"] > df["pos_hits"])) |
                  ((df["rating"] <= 2) & (df["pos_hits"] > df["neg_hits"]) & (df["neg_hits"] == 0))).astype(int)

# C/E) generic or promotional style
words = df["review_text"].str.lower().str.findall(r"\w+")
df["n_words_log"] = np.log1p(words.str.len())
df["unique_ratio"] = words.map(lambda w: len(set(w)) / max(len(w), 1))
df["emoji_count"] = df["review_text"].str.count(r"[\U0001F300-\U0001FAFF\u2600-\u27BF\u2B50]")
df["exclam_count"] = df["review_text"].str.count("!")
df["very_short"] = (words.str.len() <= 3).astype(int)

GROUPS = {
    "similarity": ["max_sim_same", "max_sim_any"],
    "timing": ["same_day_share", "date_known"],
    "mismatch": ["mismatch"],
    "style": ["n_words_log", "unique_ratio", "emoji_count", "exclam_count", "very_short"],
}
SIGNALS = [c for g in GROUPS.values() for c in g]

# transfer model trained on the public dataset
bundle = joblib.load(MODEL)
p_public = bundle["model"].predict_proba(bundle["vectorizer"].transform(df["review_text"]))[:, 1]
df["p_public"] = p_public
df["public_logit"] = np.log(np.clip(p_public, 1e-4, 1 - 1e-4) / (1 - np.clip(p_public, 1e-4, 1 - 1e-4)))

# ---------------------------------------------------------------- evaluation
lab = df[df["label"].isin(["genuine", "suspicious"])].reset_index(drop=True)
y = (lab["label"] == "suspicious").values.astype(int)
groups = lab["product_id"].values
print(f"\nEvaluating on {len(lab)} labeled reviews ({y.sum()} suspicious, {len(y) - y.sum()} genuine, "
      f"{lab['product_id'].nunique()} products)")


def lr_features(cols):
    return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))


def oof(model, X):
    return cross_val_predict(model, X, y, groups=groups, cv=LeaveOneGroupOut(), method="predict_proba")[:, 1]


def boot_auc(y_true, s, n=1000):
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y_true), len(y_true))
        if 0 < y_true[i].sum() < len(i):
            vals.append(roc_auc_score(y_true[i], s[i]))
    return np.percentile(vals, [2.5, 97.5])


def row(name, s, thr=0.5):
    pred = (s >= thr).astype(int)
    lo, hi = boot_auc(y, s)
    return {"approach": name, "roc_auc": roc_auc_score(y, s), "auc_ci95": f"{lo:.2f}-{hi:.2f}",
            "pr_auc": average_precision_score(y, s), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred), "accuracy": accuracy_score(y, pred)}


scores = {
    "A. Public model only (transfer)": lab["p_public"].values,
    "B. Rule signals only": oof(lr_features(SIGNALS), lab[SIGNALS].values),
    "C. Public model + rule signals": oof(lr_features(SIGNALS), lab[SIGNALS + ["public_logit"]].values),
    "D. TF-IDF + LR trained on Daraz": oof(
        make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True),
                      LogisticRegression(class_weight="balanced", max_iter=1000)), lab["review_text"].values),
}

table = pd.DataFrame([row(k, v) for k, v in scores.items()]).set_index("approach").round(3)
print("\nResults (B, C, D: leave-one-product-out; A: no Daraz training at all)")
print(table.to_string())

# per-language view of the transfer model
print("\nTransfer model (A) by language (AUC shown only if both classes have >= 5 reviews):")
for lg, g in lab.groupby("language"):
    yy = (g["label"] == "suspicious").values
    n1, n0 = yy.sum(), (~yy).sum()
    auc = f"{roc_auc_score(yy, g['p_public']):.3f}" if n1 >= 5 and n0 >= 5 else "n/a (too few)"
    print(f"  {lg:12s} genuine={n0:3d} suspicious={n1:3d} AUC={auc}")

# ablation: remove one signal group from approach C
print("\nAblation (approach C, ROC-AUC when a signal group is removed):")
full_cols = SIGNALS + ["public_logit"]
base_auc = roc_auc_score(y, scores["C. Public model + rule signals"])
print(f"  all signals + public model      {base_auc:.3f}")
for name, cols in GROUPS.items():
    keep = [c for c in full_cols if c not in cols]
    a = roc_auc_score(y, oof(lr_features(keep), lab[keep].values))
    print(f"  without {name:12s}            {a:.3f}  (change {a - base_auc:+.3f})")

# figures
plt.figure(figsize=(6, 5))
for k, s in scores.items():
    fpr, tpr, _ = roc_curve(y, s)
    plt.plot(fpr, tpr, label=f"{k[:2]} AUC={roc_auc_score(y, s):.2f}")
plt.plot([0, 1], [0, 1], "k--", lw=0.8)
plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
plt.title("Daraz labeled reviews: ROC"); plt.legend()
plt.tight_layout(); plt.savefig(FIG / "daraz_roc.png", dpi=150); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(9, 4))
for a, k in zip(ax, ["A. Public model only (transfer)", "C. Public model + rule signals"]):
    ConfusionMatrixDisplay.from_predictions(y, (scores[k] >= 0.5).astype(int),
                                            display_labels=["genuine", "suspicious"], cmap="Blues", ax=a, colorbar=False)
    a.set_title(k[:2] + " (threshold 0.5)")
plt.tight_layout(); plt.savefig(FIG / "daraz_confusion.png", dpi=150); plt.close()

# error analysis: most confident mistakes of approach A
lab["p_A"] = scores["A. Public model only (transfer)"]
mist = lab[(lab["p_A"] >= 0.5).astype(int) != y].assign(err=lambda d: (d["p_A"] - 0.5).abs()).sort_values("err", ascending=False)
print(f"\nApproach A mistakes: {len(mist)}. Most confident ones:")
print(mist[["review_text", "label", "language", "p_A"]].head(6).to_string(max_colwidth=70))

table.to_csv(ROOT / "docs" / "review_daraz_results.csv")
out = ROOT / "data" / "processed"
out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / "daraz_reviews_features.csv", index=False)
print("\nSaved docs/review_daraz_results.csv, two figures, and data/processed/daraz_reviews_features.csv")
