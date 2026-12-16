
from pathlib import Path

from backend.app.services.model_loading import load_artifact
import pandas as pd


# ---------- 1. Load the trained model ----------

# This file is inside backend/app/services/.
# parents[1] takes us back to backend/app/.
APP_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = APP_DIR / "models" / "seller_model_deployable.joblib"

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Seller model not found at: {MODEL_PATH}"
    )

# Only load model files created and trusted by our own project.
artifact = load_artifact(MODEL_PATH)

MODEL = artifact["model"]
FEATURE_NAMES = artifact["feature_names"]
THRESHOLD = artifact["threshold"]

# Below this share of available features no assessment is produced. Chosen from the
# robustness experiment (ml/seller_models.py, section 7): ranking quality stays useful down to about
# 40% of values present and degrades quickly below that.
MIN_COMPLETENESS = 0.4


# ---------- 2. Prediction function ----------

def predict_seller_risk(seller_features: dict) -> dict:
    """
    Predict seller suspiciousness and report data quality.

    Missing features are passed to the model's fitted imputer.
    If every feature is missing, no prediction is produced.
    """

    # Reject feature names that are not part of the trained model.
    unexpected_features = (
        set(seller_features.keys()) - set(FEATURE_NAMES)
    )

    if unexpected_features:
        raise ValueError(
            "Unexpected seller features: "
            + ", ".join(sorted(unexpected_features))
        )

    # Create one input row in exactly the order used during training.
    input_data = {
        feature: seller_features.get(feature)
        for feature in FEATURE_NAMES
    }

    input_df = pd.DataFrame(
        [input_data],
        columns=FEATURE_NAMES
    )

    # Convert invalid or non-numeric values to missing values.
    for feature in FEATURE_NAMES:
        input_df[feature] = pd.to_numeric(
            input_df[feature],
            errors="coerce"
        )

        # Treat positive and negative infinity as missing too.
        input_df[feature] = input_df[feature].replace(
            [float("inf"), float("-inf")],
            float("nan")
        )

    # ---------- 3. Measure data completeness ----------

    missing_features = [
        feature
        for feature in FEATURE_NAMES
        if pd.isna(input_df.loc[0, feature])
    ]

    total_features = len(FEATURE_NAMES)
    available_features = total_features - len(missing_features)

    data_completeness = (
        available_features / total_features
        if total_features > 0
        else 0.0
    )

    # ---------- 4. Prepare limitations ----------

    limitations = []

    if missing_features:
        limitations.append(
            "Some seller features are unavailable. "
            "The model uses its trained imputation strategy "
            "for missing values."
        )

        limitations.append(
            "The assessment may be less informative because "
            "not all model features were provided."
        )

    # ---------- 5. Handle no available information ----------

    if available_features == 0 or data_completeness < MIN_COMPLETENESS:
        limitations.append(
            "Too few seller features were available (at least "
            f"{int(MIN_COMPLETENESS * 100)}% are needed). "
            "A meaningful model prediction cannot be produced."
        )

        return {
            "available": False,
            "risk_level": "insufficient_evidence",
            "risk_score": None,
            "score_type": "model_suspiciousness_score",
            "assessment_basis": "model_score",
            "data_quality_status": (
                "no_features" if available_features == 0 else "insufficient_features"
            ),
            "data_completeness": round(data_completeness, 4),
            "available_features": available_features,
            "total_features": total_features,
            "missing_features": missing_features,
            "limitations": limitations,
            "model_name": artifact["model_name"],
            "model_version": artifact["model_version"],
        }

    # ---------- 6. Run model prediction ----------

    # The fitted pipeline handles remaining missing values
    # through the imputer learned during model training.
    suspicious_score = float(
        MODEL.predict_proba(input_df)[0, 1]
    )

    # Apply the threshold selected using validation data.
    if suspicious_score >= THRESHOLD:
        risk_level = "elevated_concern"
    else:
        risk_level = "below_threshold"

    # ---------- 7. Determine data quality status ----------

    if available_features == total_features:
        data_quality_status = "complete"
    else:
        data_quality_status = "partial"

    # ---------- 8. Return structured result ----------

    return {
        "available": True,
        "risk_level": risk_level,
        "risk_score": round(suspicious_score, 4),
        "score_type": "model_suspiciousness_score",
        "assessment_basis": "model_score",
        "decision_threshold": THRESHOLD,
        "data_quality_status": data_quality_status,
        "data_completeness": round(data_completeness, 4),
        "available_features": available_features,
        "total_features": total_features,
        "missing_features": missing_features,
        "limitations": limitations,
        "model_name": artifact["model_name"],
        "model_version": artifact["model_version"],
    }
