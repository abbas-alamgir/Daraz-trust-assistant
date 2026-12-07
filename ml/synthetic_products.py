"""
Synthetic product-listing generator (DEVELOPMENT DATA ONLY).

Products come in groups of comparable items (same category and similar price),
so we can compute 'price versus comparable listings' features later.

Listing kinds:
  normal                 label 0
  legit_discount         label 0   (real discount: hard negative)
  fake_low_price         label 1   (too cheap, huge claimed discount, thin description)
  misleading_description label 1   (normal price, repeated text, few specs)
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 7
N_GROUPS = 400

rng = np.random.default_rng(SEED)
ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "synthetic"
OUT_DIR.mkdir(parents=True, exist_ok=True)

rows = []
pid = 0
for g in range(N_GROUPS):
    base = float(np.clip(rng.lognormal(np.log(4000), 1.0), 150, 150000))
    n_items = int(rng.integers(8, 16))
    for _ in range(n_items):
        price = max(50.0, base * rng.normal(1.0, 0.12))
        spec_count = int(np.clip(rng.normal(9, 3), 0, 25))
        desc_len = float(np.clip(rng.normal(600, 250), 30, 3000))
        n_images = int(np.clip(rng.normal(5, 2), 1, 12))
        repeat_ratio = float(np.clip(rng.beta(1, 12), 0, 1))
        claimed_discount = float(np.clip(rng.normal(20, 10), 0, 60))

        kind, label = "normal", 0
        r = rng.random()
        if r < 0.05:
            kind, label = "fake_low_price", 1
            price = base * rng.uniform(0.15, 0.55)
            claimed_discount = rng.uniform(50, 90)
            spec_count = max(0, spec_count - int(rng.integers(3, 8)))
            desc_len *= rng.uniform(0.2, 0.6)
            repeat_ratio = float(rng.beta(4, 6))
        elif r < 0.09:
            kind, label = "legit_discount", 0
            price = base * rng.uniform(0.6, 0.8)
            claimed_discount = rng.uniform(30, 50)
        elif r < 0.12:
            kind, label = "misleading_description", 1
            spec_count = max(0, spec_count - int(rng.integers(4, 9)))
            repeat_ratio = float(rng.beta(5, 4))

        rows.append(
            dict(
                product_id=f"P{pid:06d}",
                group_id=f"G{g:04d}",
                price=round(price, 2),
                spec_count=spec_count,
                description_length=int(desc_len),
                n_images=n_images,
                repeat_ratio=round(repeat_ratio, 4),
                claimed_discount_pct=round(claimed_discount, 1),
                kind=kind,
                label=label,
            )
        )
        pid += 1

df = pd.DataFrame(rows)
out_path = OUT_DIR / "products_synthetic.csv"
df.to_csv(out_path, index=False)

print(f"Saved {len(df)} products in {df['group_id'].nunique()} groups to {out_path}")
print(f"Anomalous share: {df['label'].mean():.1%}")
print(df["kind"].value_counts())
