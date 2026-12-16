"""Piece 7: labeling functions (weak supervision) for Daraz reviews, written from docs/labeling_guide.md.

A labeling function (LF) looks at one review and votes SUSPICIOUS (1), GENUINE (0) or ABSTAIN (-1).
Each LF is cheap, noisy and covers only some reviews; the label model combines many of them.

Rules of the game (to keep the evaluation honest):
  * Thresholds below come from the guide's wording and common sense. They were NOT tuned on the human labels.
  * The human labels were themselves made with these signals, so agreement between LFs and human labels is partly
    circular. It measures how faithfully the rules capture the guide, not how well they find fraud.
  * Signal F ("text unrelated to the product") is NOT implemented: without labels or a product-specific model it
    cannot be written without producing many false votes on Roman Urdu reviews.
"""
import re
import sys
for _stream in (sys.stdout, sys.stderr):  # Windows consoles use cp1252: never crash on emoji in printed review text
    try:
        _stream.reconfigure(errors="replace")
    except Exception:
        pass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.app.services.product_features import description_stats  # noqa: E402
from backend.app.services.review_features import extract_features  # noqa: E402

ABSTAIN, GENUINE, SUSPICIOUS = -1, 0, 1

PROMO_PATTERNS = [
    r"highly recommend", r"must buy", r"10/10", r"best (product|seller|quality|service)", r"totally worth",
    r"worth (it|every|the)", r"love (it|this)", r"amazing", r"perfect", r"zabardast", r"lajawab", r"shandar",
    r"\brecommended\b", r"five stars?", r"fast delivery", r"👍", r"[✨💕❤🔥]",
]
SPECIFIC_PATTERNS = [
    r"\b\d+\s?(days?|din|cm|mm|kg|gm|ml|inch|hours?|weeks?|months?)\b", r"deliver", r"arriv", r"packag", r"\bsize\b",
    r"colou?r", r"\bfit", r"fabric", r"stitch", r"batter", r"warranty", r"refund", r"return", r"\bbox\b", r"wash",
    r"smell", r"broke", r"crack", r"charg", r"screen", r"taste", r"skin", r"leak", r"\bzip", r"strap", r"material",
    r"rider", r"parcel", r"\border", r"quality", r"price",
]


def build_context(df: pd.DataFrame) -> pd.DataFrame:
    """Per-review quantities the LFs vote on. Needs columns product_title, rating, review_text, review_date."""
    df = df.copy()
    df["review_text"] = df["review_text"].fillna("").astype(str)
    exact = pd.to_datetime(df["review_date"].astype(str), format="%d %b %Y", errors="coerce")
    df["_date"] = [d.date() if pd.notna(d) else None for d in exact]

    parts = []
    for _, g in df.groupby("product_title", sort=False):
        f = extract_features(g["review_text"].tolist(), g["rating"].tolist(), g["_date"].tolist())
        f.index = g.index
        parts.append(f)
    ctx = pd.concat(parts).loc[df.index].drop(columns=["nearest_idx"])

    # near-duplicate wording against EVERY other review (guide signal A says "same or another product")
    m = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True).fit_transform(df["review_text"])
    sim = (m @ m.T).toarray()
    np.fill_diagonal(sim, 0)
    ctx["global_sim"] = sim.max(axis=1)

    low = df["review_text"].str.lower()
    ctx["promo_hits"] = [sum(bool(re.search(p, t)) for p in PROMO_PATTERNS) for t in low]
    ctx["promo_hits"] += (ctx["exclam_count"] >= 3).astype(int)
    ctx["promo_hits"] += [int(description_stats(t)[1] >= 0.15) if len(t.split()) >= 6 else 0 for t in df["review_text"]]
    ctx["specific_hits"] = [sum(bool(re.search(p, t)) for p in SPECIFIC_PATTERNS) for t in low]
    ctx["n_words"] = [len(re.findall(r"\w+", t)) for t in low]
    ctx["rating"] = df["rating"].values
    return ctx


# name -> function(ctx) -> votes. Suspicious-voting LFs map to guide signals A-E; G and H vote GENUINE.
def _vote(mask, value):
    return np.where(mask, value, ABSTAIN)


LFS = {
    "A_near_duplicate":      lambda c: _vote(c["global_sim"] >= 0.75, SUSPICIOUS),
    "B_rating_text_mismatch": lambda c: _vote(c["mismatch"] == 1, SUSPICIOUS),
    "C_generic_short":       lambda c: _vote(c["n_words"] <= 4, SUSPICIOUS),
    "D_same_day_burst":      lambda c: _vote((c["date_known"] == 1) & (c["same_day_share"] >= 0.3), SUSPICIOUS),
    "E_promotional":         lambda c: _vote(c["promo_hits"] >= 2, SUSPICIOUS),
    "G_specific_detail":     lambda c: _vote((c["n_words"] >= 15) & (c["specific_hits"] >= 2), GENUINE),
}
# Rating shortcut: in OUR sample only 1-, 2- and 5-star reviews were collected and every suspicious review is 5-star,
# so "low star + some text = genuine" is right by construction. Real fake campaigns also use 1 star. Kept out of the
# main label model; shown in the LF table to make the inflation visible.
SHORTCUT_LFS = {
    "H_low_star_complaint[sample shortcut]": lambda c: _vote((c["rating"] <= 2) & (c["n_words"] >= 5), GENUINE),
}


def apply_lfs(ctx: pd.DataFrame, include_shortcuts: bool = False) -> pd.DataFrame:
    lfs = {**LFS, **(SHORTCUT_LFS if include_shortcuts else {})}
    return pd.DataFrame({name: fn(ctx) for name, fn in lfs.items()}, index=ctx.index)


# ---------------------------------------------------------------- label models
def guide_rule(votes: pd.DataFrame) -> np.ndarray:
    """The guide's own rule: >= 2 suspicious signals -> suspicious; no suspicious signal and >= 1 genuine vote
    -> genuine; anything else -> abstain (the human 'unsure')."""
    s = (votes == SUSPICIOUS).sum(axis=1).values
    g = (votes == GENUINE).sum(axis=1).values
    return np.where(s >= 2, SUSPICIOUS, np.where((s == 0) & (g >= 1), GENUINE, ABSTAIN))


def vote_score(votes: pd.DataFrame) -> np.ndarray:
    """Continuous suspicion score: suspicious votes minus 0.5 x genuine votes."""
    return (votes == SUSPICIOUS).sum(axis=1).values - 0.5 * (votes == GENUINE).sum(axis=1).values


def em_label_model(votes: pd.DataFrame, n_iter: int = 200):
    """Dawid-Skene style label model (the idea behind Snorkel), without any human labels.

    Learns, for every LF, how often it votes 1 / 0 / abstains when the true class is suspicious vs genuine, and the
    class prior, by EM from the agreement pattern alone. Assumes LFs are independent given the class (they are not,
    quite). Returns P(suspicious | votes) for every review.

    Plain EM collapsed to "everything is genuine" on our data (first run), the known failure of unsupervised label
    models. Fix, fixed in advance and not tuned: a Dirichlet prior that says "an LF is more likely to fire on its own
    class than on the other one" (the usual 'better than random' assumption), and the class prior kept in [0.02, 0.5].
    """
    L = votes.values
    cat = np.where(L == ABSTAIN, 2, L)  # categories: 0 genuine vote, 1 suspicious vote, 2 abstain
    n, m = cat.shape
    pol = np.array([int(L[L[:, j] != ABSTAIN, j][0]) for j in range(m)])  # each LF casts only one kind of vote
    A1, A0 = np.full((m, 3), 1e-3), np.full((m, 3), 1e-3)  # pseudo-counts: class suspicious / class genuine
    for j in range(m):
        A1[j, 2] = A0[j, 2] = 4.0
        A1[j, pol[j]] = 4.0 if pol[j] == 1 else 1.0
        A0[j, pol[j]] = 4.0 if pol[j] == 0 else 1.0
    s, g = (L == SUSPICIOUS).sum(1), (L == GENUINE).sum(1)
    q = np.clip((s + 0.2) / (s + g + 1.0), 0.02, 0.98)  # initial guess from raw vote counts fixes the orientation
    for _ in range(n_iter):
        pi = float(np.clip(q.mean(), 0.02, 0.5))
        th1, th0 = np.zeros((m, 3)), np.zeros((m, 3))
        for k in range(3):
            ind = (cat == k).astype(float)
            th1[:, k] = q @ ind + A1[:, k]
            th0[:, k] = (1 - q) @ ind + A0[:, k]
        th1 /= th1.sum(1, keepdims=True)
        th0 /= th0.sum(1, keepdims=True)
        logit = np.log(pi / (1 - pi)) + sum(np.log(th1[j, cat[:, j]]) - np.log(th0[j, cat[:, j]]) for j in range(m))
        new = 1 / (1 + np.exp(-np.clip(logit, -30, 30)))
        done = np.abs(new - q).max() < 1e-6
        q = new
        if done:
            break
    return q, pi, th1, th0
