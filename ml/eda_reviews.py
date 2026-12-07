"""EDA for the public fake-review dataset. Figures go to docs/figures/."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save to files, no pop-up windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

src = ROOT / "data" / "processed" / "public_reviews.csv"
if not src.exists():
    raise SystemExit("Run  python ml/load_public_reviews.py  first.")
df = pd.read_csv(src)
df["n_chars"] = df["text"].str.len()
df["n_words"] = df["text"].str.split().str.len()
df["class"] = df["label"].map({0: "genuine (OR)", 1: "computer-generated (CG)"})

print("Shape:", df.shape)
print("\nMissing values:\n", df.isna().sum())
print("\nLength and rating statistics by class:")
print(df.groupby("class")[["n_chars", "n_words", "rating"]].agg(["mean", "median", "std"]).round(2).T)

# --- Shortcut check: can text length alone predict the label? ---
auc = roc_auc_score(df["label"], df["n_words"])
auc = max(auc, 1 - auc)
print(f"\nShortcut check: ROC-AUC of word count alone = {auc:.3f}")
print("(0.5 = no signal; close to 1.0 = the dataset has an easy length shortcut)")

# 1. Class balance
plt.figure(figsize=(5, 4))
sns.countplot(data=df, x="class")
plt.title("Class balance")
plt.tight_layout()
plt.savefig(FIG / "reviews_class_balance.png", dpi=150)
plt.close()

# 2. Word count by class
cap = df["n_words"].quantile(0.99)
plt.figure(figsize=(7, 4))
sns.histplot(data=df[df["n_words"] <= cap], x="n_words", hue="class",
             bins=50, stat="density", common_norm=False)
plt.title("Review length (words) by class")
plt.tight_layout()
plt.savefig(FIG / "reviews_length_by_class.png", dpi=150)
plt.close()

# 3. Rating by class
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="rating", hue="class")
plt.title("Star rating by class")
plt.tight_layout()
plt.savefig(FIG / "reviews_rating_by_class.png", dpi=150)
plt.close()
print("\nRating distribution within each class (column %):")
print((pd.crosstab(df["rating"], df["class"], normalize="columns") * 100).round(1))

# 4. Most frequent words per class
cv = CountVectorizer(stop_words="english", min_df=5)
X = cv.fit_transform(df["text"])
vocab = np.array(cv.get_feature_names_out())
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
for ax, (lab, name) in zip(axes, [(0, "genuine (OR)"), (1, "computer-generated (CG)")]):
    counts = np.asarray(X[(df["label"] == lab).values].sum(axis=0)).ravel()
    top = counts.argsort()[::-1][:15]
    ax.barh(vocab[top][::-1], counts[top][::-1])
    ax.set_title(f"Top words: {name}")
    print(f"\nTop 15 words, {name}:", list(vocab[top]))
plt.tight_layout()
plt.savefig(FIG / "reviews_top_words.png", dpi=150)
plt.close()

print(f"\nFigures saved to {FIG}")
