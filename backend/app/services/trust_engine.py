"""Trust engine: combines the module results (seller, reviews, product, graph) into one explained assessment.

Pure logic, no model loading, so it can be tested and studied on its own (ml/trust_engine_eval.py).

How it works (all choices are assumptions, not learned: there is no end-to-end ground truth; see docs/notes_trust_engine.md)
  1. CONCERN SCALE. Each module's score is mapped to a 0-1 "concern" with a piecewise-linear map through
     (0, 0), (anchor, 0.5), (1, 1). The anchor is the module's own alert level, so 0.5 always means "at the module's alert
     boundary". Anchors: seller and product = their decision thresholds; reviews = the model's measured false-alarm rate + 0.15
     (a clean product still has about that share of reviews flagged); graph = 0.10 (10% of a product's reviewers inside
     coordinated groups is already notable).
  2. WEIGHTS. Equal nominal weights (no evidence to prefer one), each scaled by the module's RELIABILITY (how much data it had)
     and renormalised over the modules that are available. A missing module is never treated as low risk.
  3. SCORE. Weighted mean of the available concerns.
  4. ESCALATION. A weighted mean can hide one severe signal. If any module's concern is >= 0.8, the level is at least
     "Moderate risk" (score floor 0.25) and the report says why.
  5. LEVELS. < 0.25 Low, < 0.5 Moderate, < 0.75 High, otherwise Very high. If the reliable information is under 40% of the
     total the assessment is "Insufficient evidence", except that a strong alarm still gives "Moderate risk (limited
     information)": a warning, never more than Moderate from thin evidence.
"""
from typing import Dict, List, Optional

NOMINAL_WEIGHTS = {"seller": 0.25, "reviews": 0.25, "product": 0.25, "graph": 0.25}
MODULE_NAMES = {"seller": "Seller analysis", "reviews": "Review analysis", "product": "Listing analysis", "graph": "Reviewer-network analysis"}
STRONG_ALARM = 0.8
ESCALATION_FLOOR = 0.25
MIN_INFORMATION = 0.4
LEVELS = [(0.25, "Low risk"), (0.5, "Moderate risk"), (0.75, "High risk"), (1.01, "Very high risk")]
SEVERITY = {"high": 3, "medium": 2, "low": 1}
INSUFFICIENT = "Insufficient evidence"


def concern(score: Optional[float], anchor: float) -> Optional[float]:
    """Map a module score to the common 0-1 concern scale; the module's alert level (anchor) maps to 0.5."""
    if score is None:
        return None
    s, a = min(max(float(score), 0.0), 1.0), min(max(float(anchor), 0.01), 0.99)
    return 0.5 * s / a if s <= a else 0.5 + 0.5 * (s - a) / (1 - a)


def level_for(score: float) -> str:
    return next(name for limit, name in LEVELS if score < limit)


def combine(modules: Dict[str, dict], weights: Optional[Dict[str, float]] = None) -> dict:
    """modules: name -> {available, score, anchor, reliability, evidence(list of dicts), note}.
    Returns score, level, per-module contributions and flags. Works for any subset of modules."""
    w_nom = weights or NOMINAL_WEIGHTS
    total_nominal = sum(w_nom.get(m, 0.0) for m in NOMINAL_WEIGHTS)
    rows, eff = [], {}
    for name in NOMINAL_WEIGHTS:
        m = modules.get(name) or {}
        ok = bool(m.get("available")) and m.get("score") is not None
        c = concern(m.get("score"), m.get("anchor", 0.5)) if ok else None
        rel = min(max(float(m.get("reliability", 1.0)), 0.0), 1.0) if ok else 0.0
        eff[name] = w_nom.get(name, 0.0) * rel
        rows.append({"module": name, "available": ok, "concern": c, "reliability": rel, "note": m.get("note")})
    sum_eff = sum(eff.values())
    information = sum_eff / total_nominal if total_nominal else 0.0
    base = sum(eff[r["module"]] * r["concern"] for r in rows if r["available"]) / sum_eff if sum_eff > 0 else None
    for r in rows:
        r["weight"] = eff[r["module"]] / sum_eff if sum_eff > 0 and r["available"] else 0.0
        r["contribution"] = r["weight"] * r["concern"] if r["available"] and sum_eff > 0 else None
    alarming = [r["module"] for r in sorted(rows, key=lambda r: -(r["concern"] or 0)) if r["available"] and r["concern"] >= STRONG_ALARM]
    escalated = bool(alarming)

    if base is None:
        return {"score": None, "level": INSUFFICIENT, "information": 0.0, "rows": rows, "escalated": False,
                "escalation_modules": [], "partial": True, "base": None}
    score = max(base, ESCALATION_FLOOR) if escalated else base
    partial = information < MIN_INFORMATION
    if partial and escalated:
        # one strong alarm on thin evidence: warn, but never claim more than "Moderate" from under 40% of the information
        score, level = min(score, 0.49), "Moderate risk (limited information)"
    elif partial:
        level = INSUFFICIENT
    else:
        level = level_for(score)
    return {"score": round(score, 4), "level": level, "information": round(information, 4), "rows": rows, "escalated": escalated,
            "escalation_modules": alarming, "partial": partial, "base": round(base, 4)}


def summarize(result: dict) -> str:
    """One plain-language paragraph (template, not generated text). Never says 'fake' or 'fraud'."""
    avail = [r for r in result["rows"] if r["available"]]
    missing = [MODULE_NAMES[r["module"]] for r in result["rows"] if not r["available"]]
    if result["level"] == INSUFFICIENT and not avail:
        return "There was not enough information to assess this listing. No analysis module could produce a result."
    parts = []
    if result["level"] == INSUFFICIENT:
        parts.append("There is not enough reliable information for an overall assessment.")
    elif result["partial"]:
        parts.append(f"Overall assessment: {result['level']}. Only part of the information was available.")
    else:
        parts.append(f"Overall assessment: {result['level']}.")
    top = sorted(avail, key=lambda r: -(r["contribution"] or 0))
    if top and (result["score"] or 0) > 0:
        lead = top[0]
        parts.append(f"The largest contribution comes from the {MODULE_NAMES[lead['module']].lower()} "
                     f"(concern {lead['concern']:.2f} on a 0-1 scale where 0.5 is that module's alert level).")
    if result["escalated"]:
        names = ", ".join(MODULE_NAMES[m].lower() for m in result["escalation_modules"])
        parts.append(f"Strong alarm from the {names}, so the level is at least Moderate whatever the other modules say.")
    if missing:
        parts.append("Not assessed (missing data, not treated as low risk): " + ", ".join(missing) + ".")
    parts.append("This describes unusual patterns, not proof of fraud.")
    return " ".join(parts)


def rank_evidence(module_evidence: Dict[str, List[dict]], result: dict, limit: int = 8) -> List[dict]:
    """Merge module evidence: strongest first (severity, then the module's contribution to the score); data gaps last."""
    contrib = {r["module"]: (r["contribution"] or 0.0) for r in result["rows"]}
    items = []
    for module, evs in module_evidence.items():
        for e in evs:
            gap = "[data gap]" in e["description"]
            items.append((gap, -SEVERITY.get(e["severity"], 1), -contrib.get(module, 0.0), e))
    items.sort(key=lambda t: t[:3])
    return [t[3] for t in items[:limit]]
