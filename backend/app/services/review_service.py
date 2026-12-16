"""Review analysis service: flags potentially SUSPICIOUS reviews of one product (never 'fake')."""
from pathlib import Path

from backend.app.services.model_loading import load_artifact
import numpy as np

from backend.app.schemas import Evidence, ReviewBatchIn, ReviewResult
from backend.app.services.review_features import FEATURE_LABELS, extract_features

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "review_model.joblib"
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Review model not found at {MODEL_PATH}. Run: python ml/save_review_model.py")

# Only load model files created by our own project.
artifact = load_artifact(MODEL_PATH)
MODEL, FEATURES, THRESHOLD = artifact["model"], artifact["feature_names"], artifact["threshold"]

# Share of GENUINE reviews the model flags in leave-one-product-out testing: a clean product still shows about this much.
FALSE_ALARM_RATE = artifact.get("false_alarm_rate", 0.2)

# Similarity and same-day signals need other reviews to compare with.
MIN_REVIEWS = 5

LIMITATIONS = [
    f"Trained on {artifact['n_train']} hand-labeled Daraz reviews ({artifact['n_suspicious']} suspicious) from a "
    f"few dozen products; leave-one-product-out ROC-AUC {artifact['lopo_roc_auc']} "
    f"(95% CI {artifact['lopo_auc_ci95'][0]}-{artifact['lopo_auc_ci95'][1]}).",
    f"On 5-star reviews only (where every suspicious review in our sample sits) the ROC-AUC is "
    f"{artifact.get('lopo_auc_5star', 'n/a')}; a rule using only review length scores "
    f"{artifact.get('length_only_auc_5star', 'n/a')}, so the model is not yet clearly better than "
    "'short reviews look suspicious'.",
    "Labels follow written rules, not confirmed fraud, so scores mean 'looks suspicious', never 'is fake'.",
    "Sentiment lexicon is small; Urdu-script reviews are barely covered. Expect false alarms on short genuine reviews.",
]


def _severity(share: float) -> str:
    return "high" if share >= 0.3 else "medium" if share >= 0.1 else "low"


def analyze_reviews(batch: ReviewBatchIn) -> ReviewResult:
    reviews = batch.reviews
    n = len(reviews)
    if n < MIN_REVIEWS:
        return ReviewResult(
            available=False, total_reviews_analyzed=n,
            limitations=[f"At least {MIN_REVIEWS} reviews of the product are needed (got {n}): the signals compare "
                         "reviews with each other."] + LIMITATIONS)

    feats = extract_features(
        [r.text for r in reviews], [r.rating for r in reviews],
        [r.timestamp.date() if r.timestamp else None for r in reviews])
    X = feats[FEATURES]
    scores = MODEL.predict_proba(X.values)[:, 1]
    flagged = np.where(scores >= THRESHOLD)[0]

    # Batch-level evidence: how many reviews show each signal (counts of observed facts, not model output).
    ev = []

    def add(name, mask, text):
        k = int(mask.sum())
        if k:
            ev.append(Evidence(module="review_analysis", signal_name=name,
                               description=f"{k} of {n} reviews: {text}", severity=_severity(k / n)))

    add("near_duplicate_wording", (X["max_sim_same"] >= 0.7).values,
        "wording is nearly identical to another review of this product.")
    add("same_day_burst", (X["same_day_share"] >= 0.3).values,
        "posted on the same day as at least 30% of the other reviews.")
    add("rating_text_mismatch", (X["mismatch"] == 1).values, "star rating contradicts the sentiment of the text.")
    add("very_short_generic", (X["very_short"] == 1).values, "three words or fewer (generic).")

    signals = [e.description for e in ev]
    if len(flagged):
        # model-derived reasons: features that pushed the flagged reviews up most on average (not causal)
        z = MODEL[0].transform(X.values)[flagged].mean(axis=0) * MODEL[-1].coef_[0]
        top = [FEATURES[i] for i in np.argsort(-z)[:2] if z[i] > 0.1]
        if top:
            signals.append("[model-derived] Flagged reviews stand out mainly on: "
                           + "; ".join(FEATURE_LABELS[t].lower() for t in top) + ".")

    return ReviewResult(
        available=True, total_reviews_analyzed=n, potentially_suspicious=int(len(flagged)),
        suspicious_percentage=round(100 * len(flagged) / n, 1),
        # simple, interpretable score: share of reviews flagged (a false-alarm floor of about 10-20% is expected)
        risk_score=round(len(flagged) / n, 4),
        signals=signals, suspicious_review_indices=[int(i) for i in flagged],
        review_scores=[round(float(s), 4) for s in scores], evidence=ev,
        limitations=LIMITATIONS, confidence=None)
