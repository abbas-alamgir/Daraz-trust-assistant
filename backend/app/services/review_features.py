"""Review signal extraction, shared by training (ml/save_review_model.py) and the live API.

Using ONE implementation for both avoids train/serve mismatch. All signals are computed for the
reviews of ONE product (one request). They map to the labeling-guide signals:
  A near-duplicate wording      -> max_sim_same   (character n-gram TF-IDF cosine, robust to Roman Urdu spelling)
  D same-day bursts             -> same_day_share
  B rating vs text mismatch     -> mismatch       (tiny English + Roman Urdu lexicon, simple negation)
  C/E generic or promotional    -> n_words_log, unique_ratio, emoji_count, exclam_count, very_short
"""
import re
from datetime import date
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# date_known is computed but deliberately NOT a model feature: in our hand-collected data it only reflects how a
# review's date was displayed (exact vs "4 weeks ago"), so the model would learn a collection artifact and shift
# every live score when the extension always supplies dates.
FEATURES = [
    "max_sim_same", "same_day_share", "mismatch",
    "n_words_log", "unique_ratio", "emoji_count", "exclam_count", "very_short",
]

FEATURE_LABELS = {
    "max_sim_same": "Near-identical wording to another review of this product",
    "same_day_share": "Many other reviews posted on the same day",
    "date_known": "Exact posting date available",
    "mismatch": "Star rating contradicts the sentiment of the text",
    "n_words_log": "Review length",
    "unique_ratio": "Share of distinct words (repetitive wording lowers it)",
    "emoji_count": "Number of emojis",
    "exclam_count": "Number of exclamation marks",
    "very_short": "Very short, generic text",
}

POS = set("""good great excellent amazing love loved perfect best nice awesome wonderful fantastic happy
satisfied recommend recommended superb beautiful acha achha accha zabardast mast behtareen shandar
pasand badhiya lajawab khoobsurat""".split())
NEG = set("""bad worst poor broken broke fake waste wasted disappointed disappointing damaged defective
terrible horrible useless scam fraud kharab bekar ghatia toota faltu dhoka galat refund""".split())
NEGATORS = {"not", "no", "never", "nahi", "nahin", "nai", "na", "dont", "don't", "isn't", "wasn't"}
EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF\u2B50]")


def polarity(text: str):
    toks = re.findall(r"[a-z']+", text.lower())
    pos = neg = 0
    for i, t in enumerate(toks):
        flip = any(x in NEGATORS for x in toks[max(0, i - 2):i])
        if t in POS:
            neg, pos = (neg + 1, pos) if flip else (neg, pos + 1)
        elif t in NEG:
            pos, neg = (pos + 1, neg) if flip else (pos, neg + 1)
    return pos, neg


def _similarity(texts: Sequence[str]):
    """Max cosine similarity of each review to any OTHER review, and the index of that review."""
    n = len(texts)
    zeros, none = np.zeros(n), np.full(n, -1)
    if n < 2 or all(not t.strip() for t in texts):
        return zeros, none
    try:
        m = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True).fit_transform(texts)
    except ValueError:  # empty vocabulary
        return zeros, none
    sim = (m @ m.T).toarray()
    np.fill_diagonal(sim, 0)
    return sim.max(axis=1), sim.argmax(axis=1)


def extract_features(texts: Sequence[str], ratings: Sequence[int],
                     dates: Optional[Sequence[Optional[date]]] = None) -> pd.DataFrame:
    """One row per review (same order as the input). Extra column nearest_idx is NOT a model feature."""
    texts = [(t or "").strip() for t in texts]
    n = len(texts)
    dates = list(dates) if dates is not None else [None] * n
    ratings = np.asarray(ratings, dtype=float)

    max_sim, nearest = _similarity(texts)

    same_day = np.zeros(n)
    known = np.array([d is not None for d in dates], dtype=int)
    for i, d in enumerate(dates):
        if d is not None:
            same_day[i] = (sum(1 for e in dates if e == d) - 1) / max(n - 1, 1)

    pn = [polarity(t) for t in texts]
    pos, neg = np.array([p[0] for p in pn]), np.array([p[1] for p in pn])
    mismatch = (((ratings >= 4) & (neg > pos)) | ((ratings <= 2) & (pos > neg) & (neg == 0))).astype(int)

    words = [re.findall(r"\w+", t.lower()) for t in texts]
    n_words = np.array([len(w) for w in words])
    return pd.DataFrame({
        "max_sim_same": max_sim,
        "same_day_share": same_day,
        "date_known": known,
        "mismatch": mismatch,
        "n_words_log": np.log1p(n_words),
        "unique_ratio": [len(set(w)) / max(len(w), 1) for w in words],
        "emoji_count": [len(EMOJI_RE.findall(t)) for t in texts],
        "exclam_count": [t.count("!") for t in texts],
        "very_short": (n_words <= 3).astype(int),
        "nearest_idx": nearest,
    })
