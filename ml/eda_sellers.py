"""EDA for the synthetic seller data. Figures go to docs/figures/."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

src = ROOT / "data" / "synthetic" / "sellers_synthetic.csv"
if not src.exists():
    raise SystemExit("Run  python ml/synthetic_sellers.py  first.")
df = pd.read_csv(src)
df["class"] = df["label"].map({0: "legitimate", 1: "suspicious"})

print("Shape:", df.shape)
print("\nClass balance:\n", df["label"].value_counts(normalize=True).round(3))

miss = (df.isna().mean() * 100).round(1)
miss = miss[miss > 0].sort_values(ascending=False)
print("\nMissing values (%):\n", miss)

# 1. Missingness
plt.figure(figsize=(6, 3.5))
miss.plot(kind="barh")
plt.xlabel("% missing")
plt.title("Missing values per feature")
plt.tight_layout()
plt.savefig(FIG / "sellers_missing.png", dpi=150)
plt.close()

# 2. Feature distributions by class
feats = [
    ("rating", False), ("positive_rating_pct", False), ("product_count", True),
    ("review_count", True), ("account_age_days", True),
    ("rating_velocity", True), ("price_deviation", False), ("pct_1star", False),
    ("pct_5star", False),
]
fig, axes = plt.subplots(3, 3, figsize=(14, 10))
for ax, (col, use_log) in zip(axes.ravel(), feats):
    sns.histplot(data=df, x=col, hue="class", bins=40, stat="density",
                 common_norm=False, log_scale=use_log, ax=ax)
    ax.set_title(col)
plt.tight_layout()
plt.savefig(FIG / "sellers_distributions.png", dpi=150)
plt.close()

# 3. Correlation heatmap (pairwise-complete)
corr = df.drop(columns=["seller_id", "class"]).corr(numeric_only=True)
plt.figure(figsize=(9, 7))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, annot_kws={"size": 7})
plt.title("Feature correlations (including label)")
plt.tight_layout()
plt.savefig(FIG / "sellers_correlation.png", dpi=150)
plt.close()

print("\nFeature means by class:")
print(df.groupby("class").mean(numeric_only=True).round(3).T)
print(f"\nFigures saved to {FIG}")
