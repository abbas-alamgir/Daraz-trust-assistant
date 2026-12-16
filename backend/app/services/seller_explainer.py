"""Prediction-level evidence for the seller module.

Keeps three kinds of statements apart (required by the module's design notes):
  observed      facts about the supplied values, compared with the reference sellers (training data)
  model_derived how much each supplied feature changed the model's score (occlusion: hide the feature,
                let the model's median imputer fill it, see how the score moves). Not causal.
  data_gaps     features that were not available (never treated as evidence of risk)
Works with any saved artifact that has "model" (pipeline with an imputer) and "feature_names".
"""
import pandas as pd

LABELS = {
    "rating": "Overall seller rating", "positive_rating_pct": "Positive rating share (%)",
    "product_count": "Number of products", "review_count": "Review count",
    "pct_1star": "Share of 1-star ratings", "pct_2star": "Share of 2-star ratings",
    "pct_3star": "Share of 3-star ratings", "pct_4star": "Share of 4-star ratings",
    "pct_5star": "Share of 5-star ratings", "price_deviation": "Price deviation from comparable listings",
    "rating_velocity": "Rating velocity", "account_age_days": "Account age (days)",
}


def explain_seller(artifact: dict, features: dict, top_k: int = 3, min_delta: float = 0.02) -> dict:
    names, model = artifact["feature_names"], artifact["model"]
    ref = artifact.get("reference", {})
    x = pd.DataFrame([{f: features.get(f) for f in names}], columns=names).apply(pd.to_numeric, errors="coerce")
    base = float(model.predict_proba(x)[0, 1])

    model_derived, observed, gaps = [], [], []
    for f in names:
        v = x.at[0, f]
        label = LABELS.get(f, f)
        if pd.isna(v):
            gaps.append(f)
            continue
        hidden = x.copy()
        hidden.at[0, f] = float("nan")          # model's imputer replaces it with the training median
        delta = base - float(model.predict_proba(hidden)[0, 1])
        if abs(delta) >= min_delta:
            model_derived.append({
                "signal_name": f, "source": "model_derived", "observed_value": float(v),
                "effect_on_score": round(delta, 4), "direction": "raises" if delta > 0 else "lowers",
                "description": f"{label} = {v:.4g} {'raised' if delta > 0 else 'lowered'} the model's "
                               f"suspiciousness score by {abs(delta):.2f} compared with a typical seller value."})
        q = ref.get(f)
        if q:  # [p5, p25, p50, p75, p95] of the reference (training) sellers
            if v >= q[4]:
                observed.append({"signal_name": f, "source": "observed", "observed_value": float(v),
                                 "description": f"{label} ({v:.4g}) is above the 95th percentile of "
                                                f"reference sellers ({q[4]:.4g}). Unusual, not proof of fraud."})
            elif v <= q[0]:
                observed.append({"signal_name": f, "source": "observed", "observed_value": float(v),
                                 "description": f"{label} ({v:.4g}) is below the 5th percentile of "
                                                f"reference sellers ({q[0]:.4g}). Unusual, not proof of fraud."})
    model_derived.sort(key=lambda d: -abs(d["effect_on_score"]))
    return {"score": round(base, 4), "model_derived": model_derived[:top_k], "observed": observed,
            "data_gaps": gaps}


def to_evidence_list(expl: dict) -> list:
    """Flatten into dicts compatible with the API Evidence schema (module, signal_name, description, severity)."""
    out = []
    for d in expl["model_derived"]:
        e = d["effect_on_score"]
        # only factors that RAISE the suspiciousness score count as warning signs; protective factors stay "low"
        sev = "low" if e <= 0 else "high" if e >= 0.15 else "medium" if e >= 0.05 else "low"
        out.append({"module": "seller_analysis", "signal_name": d["signal_name"],
                    "description": "[model-derived] " + d["description"], "severity": sev})
    for d in expl["observed"]:
        out.append({"module": "seller_analysis", "signal_name": d["signal_name"],
                    "description": "[observed] " + d["description"], "severity": "low"})
    if expl["data_gaps"]:
        out.append({"module": "seller_analysis", "signal_name": "missing_data",
                    "description": "[data gap] Not available, not treated as evidence of risk: "
                                   + ", ".join(expl["data_gaps"]), "severity": "low"})
    return out
