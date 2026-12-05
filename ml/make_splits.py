"""Create leakage-safe train/val/test splits for all datasets.

Reviews  : near-duplicate review groups (TF-IDF cosine >= 0.90) stay in one split.
Sellers  : independent rows, stratified split.
Products : comparable-product groups stay in one split.
Ratio    : about 71% train / 14% val / 14% test, class ratio kept similar.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
SYN = ROOT / "data" / "synthetic"
SEED = 42
NEAR_DUP_THRESHOLD = 0.90


def split_three(y, groups, seed=SEED):
    """~70/15/15, stratified by y, groups never shared across parts."""
    n = len(y)
    idx_all = np.arange(n)
    sg = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
    rest_idx, test_idx = next(sg.split(idx_all, y, groups))
    sg2 = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=seed)
    tr_rel, va_rel = next(sg2.split(rest_idx, y[rest_idx], groups[rest_idx]))
    split = np.empty(n, dtype=object)
    split[rest_idx[tr_rel]] = "train"
    split[rest_idx[va_rel]] = "val"
    split[test_idx] = "test"
    # leakage check: no group appears in two parts
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert not (set(groups[split == a]) & set(groups[split == b])), f"leak {a}/{b}"
    return split


def report(name, df, label_col="label"):
    print(f"\n=== {name} ===")
    t = df.groupby("split")[label_col].agg(rows="size", positive_rate="mean")
    print(t.reindex(["train", "val", "test"]).round(3))


# ---------- Reviews: near-duplicate groups ----------
src = PROC / "public_reviews.csv"
if not src.exists():
    raise SystemExit("Run  python ml/load_public_reviews.py  first.")
reviews = pd.read_csv(src).reset_index(drop=True)
print("Finding near-duplicate review groups (takes a few minutes)...")

def build_tfidf(max_df):
    v = TfidfVectorizer(stop_words="english", max_df=max_df, max_features=50000,
                        sublinear_tf=True, dtype=np.float32)
    return v.fit_transform(reviews["text"])  # no labels used: no leakage into models


try:
    X = build_tfidf(0.2)  # ignore words that appear in more than 20% of reviews
except ValueError:  # tiny or very repetitive text collections
    print("Note: max_df=0.2 removed every word; falling back to max_df=1.0")
    X = build_tfidf(1.0)
XT = X.T.tocsr()
rows, cols = [], []
CHUNK = 1000
for start in range(0, X.shape[0], CHUNK):
    sim = (X[start:start + CHUNK] @ XT).toarray()
    r, c = np.where(sim >= NEAR_DUP_THRESHOLD)
    rows.append(r + start)
    cols.append(c)
    if (start // CHUNK) % 10 == 0:
        print(f"  processed {min(start + CHUNK, X.shape[0])}/{X.shape[0]}")
rows, cols = np.concatenate(rows), np.concatenate(cols)
adj = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(X.shape[0],) * 2)
n_groups, group_ids = connected_components(adj, directed=False)
reviews["near_dup_group"] = group_ids

sizes = reviews.groupby("near_dup_group").size()
multi = sizes[sizes > 1]
print(f"\nNear-duplicate groups: {n_groups} groups for {len(reviews)} reviews")
print(f"Groups with 2+ reviews: {len(multi)}; reviews inside them: {multi.sum()}; largest group: {sizes.max()}")
purity = reviews[reviews["near_dup_group"].isin(multi.index)].groupby("near_dup_group")["label"].nunique()
print(f"Multi-review groups mixing both classes: {(purity > 1).sum()} of {len(multi)}")

reviews["split"] = split_three(reviews["label"].values, reviews["near_dup_group"].values)
reviews.to_csv(PROC / "reviews_split.csv", index=False)
report("Reviews", reviews)

# ---------- Sellers: independent rows ----------
sellers = pd.read_csv(SYN / "sellers_synthetic.csv")
sellers["split"] = split_three(sellers["label"].values, np.arange(len(sellers)))
sellers.to_csv(PROC / "sellers_split.csv", index=False)
report("Sellers", sellers)

# ---------- Products: keep comparable groups together ----------
products = pd.read_csv(SYN / "products_synthetic.csv")
gcodes = products["group_id"].astype("category").cat.codes.values
products["split"] = split_three(products["label"].values, gcodes)
products.to_csv(PROC / "products_split.csv", index=False)
report("Products", products)

print(f"\nSaved split files to {PROC}")
