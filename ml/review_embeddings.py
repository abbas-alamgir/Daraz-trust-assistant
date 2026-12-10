"""Piece 4, step 3: multilingual sentence embeddings, similarity, clustering on Daraz reviews.

Needs:  pip install sentence-transformers   (downloads ~470 MB model on first run)
Needs:  data/processed/daraz_reviews_features.csv  (made by ml/review_daraz_eval.py)

1. Embed every Daraz review (English, Roman Urdu, Urdu script) with a multilingual model.
2. Near-duplicate detection: TF-IDF character similarity vs embedding similarity.
3. Clustering (K-Means, DBSCAN): do suspicious reviews gather in groups?
4. Classifiers on embeddings / signals, leave-one-product-out, with bootstrap CIs.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_score, recall_score,
                             roc_auc_score, silhouette_score)
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    raise SystemExit("Run:  python -m pip install sentence-transformers")

MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
SEED = 42
ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs" / "figures"
SRC = ROOT / "data" / "processed" / "daraz_reviews_features.csv"
if not SRC.exists():
    raise SystemExit("Run  python ml/review_daraz_eval.py  first.")
FIG.mkdir(parents=True, exist_ok=True)

SIGNALS = ["max_sim_same", "max_sim_any", "same_day_share", "date_known", "mismatch",
           "n_words_log", "unique_ratio", "emoji_count", "exclam_count", "very_short"]
df = pd.read_csv(SRC)
df["review_text"] = df["review_text"].fillna("").astype(str)

# ---------------------------------------------------------------- 1. embeddings
print(f"Embedding {len(df)} reviews with {MODEL_NAME} ...")
E = np.asarray(SentenceTransformer(MODEL_NAME).encode(
    df["review_text"].tolist(), batch_size=32, normalize_embeddings=True, show_progress_bar=False))
np.save(ROOT / "data" / "processed" / "daraz_embeddings.npy", E)
print("Embedding matrix:", E.shape)

sim = E @ E.T
np.fill_diagonal(sim, 0)
same = df["product_id"].values[:, None] == df["product_id"].values[None, :]
df["max_emb_same"] = np.where(same, sim, 0).max(axis=1)
df["max_emb_any"] = sim.max(axis=1)

# ---------------------------------------------------------------- 2. near-duplicate detection
lab = df[df["label"].isin(["genuine", "suspicious"])].reset_index(drop=True)
has_a = lab["label_reason"].fillna("").str.contains(r"\bA\b")
keep = has_a | (lab["label"] == "genuine")
print(f"\n2) Near-duplicate detection: {has_a.sum()} reviews labeled with signal A (similar wording) "
      f"vs {(lab['label'] == 'genuine').sum()} genuine")
if has_a.sum() >= 3:
    for col, nm in [("max_sim_same", "TF-IDF char similarity"), ("max_emb_same", "Sentence-embedding similarity")]:
        print(f"  {nm:32s} ROC-AUC = {roc_auc_score(has_a[keep], lab.loc[keep, col]):.3f}")
else:
    print("  too few signal-A reviews to compare")

pairs = [(sim[i, j], i, j) for i in range(len(df)) for j in range(i + 1, len(df)) if same[i, j]]
pairs.sort(reverse=True)
print("\nMost similar same-product pairs (embedding cosine):")
for s, i, j in pairs[:8]:
    print(f"  {s:.3f} [{df.label[i]}|{df.label[j]}] {df.review_text[i][:55]!r} <-> {df.review_text[j][:55]!r}")

# ---------------------------------------------------------------- 3. clustering
best_k, best_s = 0, -1
for k in range(4, 13):
    s = silhouette_score(E, KMeans(k, n_init=10, random_state=SEED).fit_predict(E), metric="cosine")
    if s > best_s:
        best_k, best_s = k, s
df["kmeans"] = KMeans(best_k, n_init=10, random_state=SEED).fit_predict(E)
df["dbscan"] = DBSCAN(eps=0.25, min_samples=3, metric="cosine").fit_predict(E)
print(f"\n3) Clustering. K-Means k={best_k} (silhouette {best_s:.3f}); "
      f"DBSCAN clusters={len(set(df['dbscan'])) - (1 if -1 in set(df['dbscan']) else 0)}, "
      f"noise points={(df['dbscan'] == -1).sum()}")
overall = (lab["label"] == "suspicious").mean()
print(f"Overall suspicious share among labeled reviews: {overall:.2f}")
for col in ("kmeans", "dbscan"):
    g = df[df["label"].isin(["genuine", "suspicious"]) & (df[col] != -1)].groupby(col).agg(
        size=("label", "size"), suspicious_share=("label", lambda s: (s == "suspicious").mean()))
    g = g[g["size"] >= 5].sort_values("suspicious_share", ascending=False).round(2)
    print(f"\n{col}: clusters with >= 5 labeled reviews, highest suspicious share first")
    print(g.head(5).to_string())
    if len(g):
        top = g.index[0]
        ex = df[(df[col] == top)]["review_text"].head(3).str[:70].tolist()
        print("  examples from top cluster:", ex)

xy = PCA(n_components=2, random_state=SEED).fit_transform(E)
plt.figure(figsize=(6.5, 5))
for lbl, c in [("genuine", "tab:blue"), ("suspicious", "tab:red"), ("unsure", "lightgray")]:
    m = (df["label"] == lbl).values
    plt.scatter(xy[m, 0], xy[m, 1], s=14, c=c, label=lbl, alpha=0.7)
plt.legend(); plt.title("Daraz review embeddings (PCA)")
plt.tight_layout(); plt.savefig(FIG / "daraz_embeddings_pca.png", dpi=150); plt.close()

# ---------------------------------------------------------------- 4. classifiers (leave-one-product-out)
lab = df[df["label"].isin(["genuine", "suspicious"])].reset_index(drop=True)
y = (lab["label"] == "suspicious").values.astype(int)
groups = lab["product_id"].values
Elab = E[df.index[df["label"].isin(["genuine", "suspicious"])]]
SIG2 = [c for c in SIGNALS if c not in ("max_sim_same", "max_sim_any")] + ["max_emb_same", "max_emb_any"]


def oof(model, X):
    return cross_val_predict(model, X, y, groups=groups, cv=LeaveOneGroupOut(), method="predict_proba")[:, 1]


def lr(): return LogisticRegression(class_weight="balanced", max_iter=2000)


def boot_ci(s, n=1000):
    rng, vals = np.random.default_rng(SEED), []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            vals.append(roc_auc_score(y[i], s[i]))
    return np.percentile(vals, [2.5, 97.5])


def combo(sig_cols):
    X = np.hstack([lab[sig_cols].values, Elab])
    idx = list(range(len(sig_cols)))
    return X, make_pipeline(ColumnTransformer([("s", StandardScaler(), idx)], remainder="passthrough"), lr())


Xc, mc = combo(SIGNALS)
Xc2, mc2 = combo(SIG2)
scores = {
    "Signals (TF-IDF similarity)": oof(make_pipeline(StandardScaler(), lr()), lab[SIGNALS].values),
    "Signals (embedding similarity)": oof(make_pipeline(StandardScaler(), lr()), lab[SIG2].values),
    "Embeddings only": oof(lr(), Elab),
    "Embeddings + signals": oof(mc, Xc),
    "Embeddings + signals (emb. similarity)": oof(mc2, Xc2),
}
rows = []
for k, s in scores.items():
    lo, hi = boot_ci(s)
    pred = (s >= 0.5).astype(int)
    rows.append({"approach": k, "roc_auc": roc_auc_score(y, s), "auc_ci95": f"{lo:.2f}-{hi:.2f}",
                 "pr_auc": average_precision_score(y, s), "precision": precision_score(y, pred, zero_division=0),
                 "recall": recall_score(y, pred), "f1": f1_score(y, pred)})
table = pd.DataFrame(rows).set_index("approach").round(3)
print(f"\n4) Leave-one-product-out on {len(lab)} labeled Daraz reviews ({y.sum()} suspicious):")
print(table.to_string())
table.to_csv(ROOT / "docs" / "review_embeddings_results.csv")
print("\nSaved docs/review_embeddings_results.csv, docs/figures/daraz_embeddings_pca.png")
