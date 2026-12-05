"""
Synthetic seller generator (DEVELOPMENT DATA ONLY).

Why it exists: no public dataset labels Daraz sellers as fraudulent.
Results on this data must NEVER be presented as real-world performance.

Design choices (document these in the report):
- ~12% suspicious sellers (class imbalance, as in real fraud data)
- suspicious sellers come in 3 styles, so the classes are not one blob
- 20% of suspicious sellers look almost legitimate (hard positives)
- 10% of legitimate sellers are brand-new with few reviews (hard negatives)
- 2% label noise
- features go missing at random, because the public Daraz page hides some
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_SELLERS = 6000
SUSPICIOUS_RATE = 0.12
LABEL_NOISE = 0.02

rng = np.random.default_rng(SEED)
ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "synthetic"
OUT_DIR.mkdir(parents=True, exist_ok=True)

STARS = np.array([1, 2, 3, 4, 5])


def legit_profile():
    dist = rng.dirichlet([0.7, 0.5, 0.9, 2.5, 8.0])
    products = int(np.clip(rng.lognormal(3.0, 1.0), 1, 2000))
    age = rng.exponential(900) + 30
    reviews = int(max(5, rng.normal(products * 12, products * 6)))
    return dict(
        dist=dist,
        product_count=products,
        account_age_days=age,
        review_count=reviews,
        price_deviation=rng.normal(0.0, 0.15),
        rating_velocity=rng.lognormal(-0.3, 0.6),
    )


def new_legit_profile():
    p = legit_profile()
    p["account_age_days"] = rng.exponential(60) + 5
    p["review_count"] = int(rng.integers(3, 60))
    p["product_count"] = int(rng.integers(1, 30))
    p["rating_velocity"] = rng.lognormal(0.3, 0.5)
    return p


def suspicious_profile():
    style = rng.choice(["polarized", "all_five", "new_burst"])
    if style == "polarized":
        dist = rng.dirichlet([6.0, 0.6, 0.4, 0.8, 9.0])
        age = rng.exponential(300) + 20
    elif style == "all_five":
        dist = rng.dirichlet([0.15, 0.1, 0.1, 0.4, 14.0])
        age = rng.exponential(250) + 20
    else:  # new_burst
        dist = rng.dirichlet([0.3, 0.2, 0.2, 0.6, 12.0])
        age = rng.exponential(60) + 5
    if rng.random() < 0.5:
        products = int(rng.integers(1, 6))
    else:
        products = int(rng.integers(300, 3000))
    reviews = int(max(10, age * rng.uniform(2, 15)))
    return dict(
        dist=dist,
        product_count=products,
        account_age_days=age,
        review_count=reviews,
        price_deviation=rng.normal(-0.45, 0.25),
        rating_velocity=rng.lognormal(1.2, 0.6),
    )


def blurred_suspicious_profile():
    """Suspicious seller that looks almost legitimate (hard positive)."""
    p = legit_profile()
    p["price_deviation"] = rng.normal(-0.2, 0.2)
    p["rating_velocity"] = rng.lognormal(0.2, 0.6)
    return p


rows = []
for i in range(N_SELLERS):
    is_susp = rng.random() < SUSPICIOUS_RATE
    if is_susp:
        p = blurred_suspicious_profile() if rng.random() < 0.20 else suspicious_profile()
    else:
        p = new_legit_profile() if rng.random() < 0.10 else legit_profile()

    d = p["dist"]
    rating = float(np.clip(d @ STARS + rng.normal(0, 0.05), 1, 5))
    positive_pct = float(np.clip((d[3] + d[4]) * 100 + rng.normal(0, 2), 0, 100))

    label = int(is_susp)
    if rng.random() < LABEL_NOISE:
        label = 1 - label

    rows.append(
        dict(
            seller_id=f"S{i:05d}",
            rating=round(rating, 3),
            positive_rating_pct=round(positive_pct, 2),
            product_count=p["product_count"],
            review_count=p["review_count"],
            pct_1star=round(d[0], 4),
            pct_2star=round(d[1], 4),
            pct_3star=round(d[2], 4),
            pct_4star=round(d[3], 4),
            pct_5star=round(d[4], 4),
            price_deviation=round(p["price_deviation"], 4),
            rating_velocity=round(p["rating_velocity"], 4),
            account_age_days=int(p["account_age_days"]),
            label=label,
        )
    )

df = pd.DataFrame(rows)

# Missing features (the public page does not always show them)
missing_rates = {
    "account_age_days": 0.40,
    "rating_velocity": 0.30,
    "price_deviation": 0.15,
}
for col, rate in missing_rates.items():
    df.loc[rng.random(len(df)) < rate, col] = np.nan

dist_cols = ["pct_1star", "pct_2star", "pct_3star", "pct_4star", "pct_5star"]
df.loc[rng.random(len(df)) < 0.20, dist_cols] = np.nan

out_path = OUT_DIR / "sellers_synthetic.csv"
df.to_csv(out_path, index=False)

print(f"Saved {len(df)} sellers to {out_path}")
print(f"Suspicious share: {df['label'].mean():.1%}")
print("\nMissing values per column:")
print(df.isna().sum()[df.isna().sum() > 0])
