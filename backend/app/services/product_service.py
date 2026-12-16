"""Listing (product) anomaly service: how unusual is this listing compared with typical listings?

The score is an ANOMALY PERCENTILE (share of reference listings that look more normal), not a probability of
fraud. The model was fitted on SYNTHETIC listings, so this is a proof of concept.
"""
import math
from pathlib import Path

from backend.app.services.model_loading import load_artifact
import numpy as np
import pandas as pd

from backend.app.schemas import Evidence, ProductIn, ProductResult
from backend.app.services import product_detectors  # noqa: F401  (needed to unpickle the saved model)
from backend.app.services.product_features import FEATURE_LABELS, FEATURES, features_from_product

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "product_model.joblib"
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Product model not found at {MODEL_PATH}. Run: python ml/product_models.py")

# Only load model files created by our own project.
artifact = load_artifact(MODEL_PATH)
MODEL, THRESHOLD = artifact["model"], artifact["threshold"]
REFERENCE = artifact["reference_scores"]
REF_STATS = artifact["reference"]

# Same rule as the seller module: the robustness experiment (docs/product_ablation.csv, ml/product_models.py,
# section 6) shows ranking quality stays useful with about 40% of values hidden, so we need about 40% present.
MIN_COMPLETENESS = 0.4

# Features that come from the same page element are hidden together when measuring their effect.
GROUPS = {
    "Price versus comparable listings": ["log_rel_price", "robust_z"],
    "Number of specification lines": ["spec_count"],
    "Description (length, repeated wording)": ["log_desc_len", "repeat_ratio"],
    "Number of images": ["n_images"],
    "Claimed discount": ["discount_pct"],
}

LIMITATIONS = [
    "The model was fitted on synthetic listings. The score says how unusual a listing looks, not that it is fraud, "
    "and says nothing proven about real Daraz listings.",
    "The score is an anomaly percentile (share of reference listings that look more normal), not a probability.",
    "Genuine unusual listings (new brands, clearance sales, niche products) can also look anomalous.",
    "Repeated-wording share is computed from the description text with our own definition, not validated on real pages.",
]


def _frame(feats: dict) -> pd.DataFrame:
    return pd.DataFrame([{f: feats.get(f, math.nan) for f in FEATURES}], columns=FEATURES)


def _percentile(raw: float) -> float:
    return float(np.searchsorted(REFERENCE, raw) / len(REFERENCE))


def _observed(p: ProductIn, feats: dict) -> list:
    """Plain facts about this listing that are unusual compared with the reference listings."""
    out = []

    def tail(name):
        v, q = feats.get(name), REF_STATS.get(name)
        if v is None or q is None or math.isnan(v):
            return None
        return "high" if v >= q[4] else "low" if v <= q[0] else None

    t = tail("log_rel_price")
    if t:
        pct = abs(math.expm1(feats["log_rel_price"])) * 100
        out.append(("log_rel_price", f"The price is {pct:.0f}% {'below' if t == 'low' else 'above'} the median of "
                                     f"{len(p.comparable_prices)} comparable listings."))
    if tail("discount_pct") == "high":
        out.append(("discount_pct", f"The listing claims a {feats['discount_pct']:.0f}% discount, larger than for 95% of reference listings."))
    if tail("spec_count") == "low":
        out.append(("spec_count", f"Only {int(feats['spec_count'])} specification lines (reference listings have about "
                                  f"{REF_STATS['spec_count'][2]:.0f})."))
    if tail("log_desc_len") == "low":
        out.append(("log_desc_len", f"The description is very short ({math.expm1(feats['log_desc_len']):.0f} characters)."))
    if tail("repeat_ratio") == "high":
        out.append(("repeat_ratio", f"{feats['repeat_ratio'] * 100:.0f}% of the description's word triples are repeats (copy-pasted or padded text)."))
    if tail("n_images") == "low":
        out.append(("n_images", f"Only {int(feats['n_images'])} image(s)."))
    return out


def analyze_product(p: ProductIn) -> ProductResult:
    feats = features_from_product(p)
    x = _frame(feats)
    missing = [f for f in FEATURES if pd.isna(x.at[0, f])]
    total, available = len(FEATURES), len(FEATURES) - len(missing)
    completeness = available / total

    limitations = list(LIMITATIONS)
    if missing:
        limitations.append("Some listing details were not provided (" + ", ".join(missing) + "); the model replaced "
                           "them with typical values, so the assessment is less informative.")
    common = dict(score_type="anomaly_percentile", assessment_basis="model_score",
                  data_completeness=round(completeness, 4), available_features=available,
                  total_features=total, missing_features=missing)

    if completeness < MIN_COMPLETENESS:
        return ProductResult(
            available=False, risk_level="insufficient_evidence", risk_score=None,
            data_quality_status="no_features" if available == 0 else "insufficient_features",
            limitations=[f"Too few listing details were available (at least {int(MIN_COMPLETENESS * 100)}% are "
                         "needed). Send the price with comparable prices, the claimed original price, the number "
                         "of specification lines, the description and the image list."] + limitations, **common)

    raw = float(MODEL.score(x.values)[0])
    score = _percentile(raw)

    # model-derived: "if ONLY this group of details differed from a typical listing, how unusual would the listing
    # look?" (all other details are replaced by typical values). Hiding one group at a time would under-report,
    # because the signals overlap: with several unusual details, removing one barely moves the score.
    # Not causal.
    evidence, derived = [], []
    for label, cols in GROUPS.items():
        if all(c in missing for c in cols):
            continue
        only = _frame({})
        only[cols] = x[cols].values
        pct = _percentile(float(MODEL.score(only.values)[0]))
        if pct >= 0.75:  # only groups that, alone, put the listing in the most unusual quarter
            derived.append((label, pct))
    for label, pct in sorted(derived, key=lambda d: -d[1])[:3]:
        evidence.append(Evidence(
            module="product_analysis", signal_name=label.lower().replace(" ", "_"),
            severity="high" if pct >= 0.9 else "medium",
            description=f"[model-derived] On its own, the {label.lower()} would make this listing look more unusual "
                        f"than {pct * 100:.0f}% of reference listings."))
    for name, text in _observed(p, feats):
        evidence.append(Evidence(module="product_analysis", signal_name=name, severity="medium",
                                 description="[observed] " + text + " Unusual, not proof of fraud."))
    if missing:
        evidence.append(Evidence(module="product_analysis", signal_name="missing_data", severity="low",
                                 description="[data gap] Not available, not treated as evidence of risk: " + ", ".join(missing)))

    return ProductResult(
        available=True, risk_level="elevated_concern" if raw >= THRESHOLD else "below_threshold",
        risk_score=round(score, 4), decision_threshold=round(_percentile(THRESHOLD), 4),
        signals=[e.description for e in evidence], evidence=evidence,
        data_quality_status="complete" if not missing else "partial", limitations=limitations, **common)
