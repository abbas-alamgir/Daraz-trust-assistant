"""Listing (product) features, shared by training (ml/product_models.py) and the live API.

Deployable features (what a Daraz product page can supply). A value that cannot be computed is NaN, never 0,
so the model's imputer treats it as "unknown" and the report lists it as a data gap.

  log_rel_price     log(price / median of comparable prices)        0 = typical, -0.7 = half the usual price
  robust_z          (price - median) / (1.4826 * MAD), clipped      how many "typical spreads" away from comparables
  spec_count        number of specification lines
  log_desc_len      log(1 + description length in characters)
  n_images          number of product images
  repeat_ratio      share of repeated word triples in the description (copy-pasted, padded text)
  discount_pct      claimed discount = (original price - price) / original price * 100
"""
import math
import re
from typing import Optional, Sequence

import numpy as np

FEATURES = ["log_rel_price", "robust_z", "spec_count", "log_desc_len", "n_images", "repeat_ratio", "discount_pct"]

FEATURE_LABELS = {
    "log_rel_price": "Price relative to comparable listings",
    "robust_z": "Price distance from comparable listings (robust z-score)",
    "spec_count": "Number of specification lines",
    "log_desc_len": "Description length",
    "n_images": "Number of images",
    "repeat_ratio": "Repeated wording in the description",
    "discount_pct": "Claimed discount (%)",
}

MIN_COMPARABLES = 3  # fewer comparable prices than this: price features are unknown


def price_features(price: Optional[float], comparables: Sequence[float]):
    """(log_rel_price, robust_z) from a price and the prices of comparable listings (excluding itself)."""
    comps = np.asarray([c for c in comparables if c is not None and c > 0], dtype=float)
    if price is None or price <= 0 or len(comps) < MIN_COMPARABLES:
        return math.nan, math.nan
    med = float(np.median(comps))
    mad = 1.4826 * float(np.median(np.abs(comps - med)))
    scale = max(mad, 0.01 * med)  # floor: near-identical comparables must not blow the z-score up
    return math.log(price / med), float(np.clip((price - med) / scale, -10, 10))


def description_stats(text: Optional[str]):
    """(description length in characters, repeated word-triple share). NaN when there is no description.

    NOTE: the synthetic data has a ready-made repeat_ratio column; this text-based definition is our own
    approximation for live pages and has not been validated on real Daraz listings.
    """
    if text is None or not text.strip():
        return math.nan, math.nan
    words = re.findall(r"\w+", text.lower())
    if len(words) < 4:
        return float(len(text)), 0.0
    triples = [tuple(words[i:i + 3]) for i in range(len(words) - 2)]
    return float(len(text)), 1 - len(set(triples)) / len(triples)


def discount_percent(price: Optional[float], original_price: Optional[float]) -> float:
    if price is None or original_price is None or original_price <= 0 or price <= 0:
        return math.nan
    return float(np.clip((original_price - price) / original_price * 100, 0, 100))


def features_from_product(p) -> dict:
    """Build the feature dict from an API ProductIn (schemas.ProductIn)."""
    log_rel, z = price_features(p.price, p.comparable_prices)
    length, repeat = description_stats(p.description)
    return {
        "log_rel_price": log_rel,
        "robust_z": z,
        "spec_count": float(p.spec_count) if p.spec_count is not None else math.nan,
        "log_desc_len": math.log1p(length) if not math.isnan(length) else math.nan,
        "n_images": float(len(p.image_urls)) if p.image_urls else math.nan,  # empty list = "not provided"
        "repeat_ratio": repeat,
        "discount_pct": discount_percent(p.price, p.original_price),
    }
