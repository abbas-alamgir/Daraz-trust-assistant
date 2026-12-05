"""EDA for the synthetic product-listing data. Figures go to docs/figures/."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

src = ROOT / "data" / "synthetic" / "products_synthetic.csv"
if not src.exists():
    raise SystemExit("Run  python ml/synthetic_products.py  first.")
df = pd.read_csv(src)

# Price relative to comparable listings (same group)
df["rel_price"] = df["price"] / df.groupby("group_id")["price"].transform("median")

print("Shape:", df.shape)
print("\nListing kinds:\n", df["kind"].value_counts())
print("\nFeature means by kind:")
print(df.groupby("kind")[["rel_price", "spec_count", "description_length",
                          "repeat_ratio", "claimed_discount_pct"]].mean().round(3))

order = ["normal", "legit_discount", "fake_low_price", "misleading_description"]
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, col in zip(axes.ravel(), ["rel_price", "spec_count", "description_length",
                                  "repeat_ratio", "claimed_discount_pct", "n_images"]):
    sns.boxplot(data=df, x="kind", y=col, order=order, ax=ax)
    ax.set_title(col)
    ax.tick_params(axis="x", rotation=25)
    ax.set_xlabel("")
plt.tight_layout()
plt.savefig(FIG / "products_boxplots.png", dpi=150)
plt.close()

plt.figure(figsize=(7, 4))
sns.histplot(data=df, x="rel_price", hue="kind", bins=60, stat="density", common_norm=False)
plt.title("Price relative to group median")
plt.tight_layout()
plt.savefig(FIG / "products_rel_price.png", dpi=150)
plt.close()

print(f"\nFigures saved to {FIG}")
