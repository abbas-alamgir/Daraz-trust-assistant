
from backend.app.schemas import Evidence, SellerIn, SellerResult
from backend.app.services.seller_explainer import explain_seller, to_evidence_list
from backend.app.services.seller_predictor import artifact, predict_seller_risk

SYNTHETIC_NOTE = (
    "The model was trained on synthetic seller data. Its score is a model suspiciousness score, "
    "not a calibrated probability of fraud."
)


def seller_to_model_features(seller: SellerIn) -> dict:
    """
    Convert API seller information into the 10 features
    expected by the deployable seller model (10 features).
    """

    # Map the features that are directly available in the API request.
    features = {
        "rating": seller.rating,
        "positive_rating_pct": seller.positive_rating_pct,
        "product_count": seller.product_count,
        "review_count": seller.review_count,
        "account_age_days": seller.account_age_days,

        # These require additional historical or comparison data.
        # We must not invent values for them.
    }

    # Obtain the seller's rating distribution.
    # Expected keys: "1", "2", "3", "4", "5".
    distribution = seller.rating_distribution or {}

    # Read the number of ratings for each star level.
    rating_counts = {}

    for star in range(1, 6):
        count = distribution.get(str(star), distribution.get(star, 0))

        # Treat missing counts as zero, but reject negative counts.
        count = 0 if count is None else count

        if count < 0:
            raise ValueError("Rating distribution counts cannot be negative.")

        rating_counts[star] = count

    # Calculate the total number of ratings in the distribution.
    total_ratings = sum(rating_counts.values())

    # Convert counts into proportions between 0 and 1.
    # This matches the format used when training our model.
    for star in range(1, 6):
        feature_name = f"pct_{star}star"

        if total_ratings > 0:
            features[feature_name] = (
                rating_counts[star] / total_ratings
            )
        else:
            # No usable distribution means these features are missing.
            features[feature_name] = None

    return features


def analyze_seller(seller: SellerIn) -> SellerResult:
    """
    Run seller risk prediction and return the API response schema.
    """

    # Step 1: Convert API input into model features.
    seller_features = seller_to_model_features(seller)

    # Step 2: Get the prediction from the trained ML model.
    prediction = predict_seller_risk(seller_features)

    # Step 3: Convert the predictor output into our API schema.
    evidence = []
    if prediction["available"]:
        expl = explain_seller(artifact, seller_features)
        evidence = [Evidence(**e) for e in to_evidence_list(expl)]

    result = SellerResult(
        module="seller_analysis",
        available=prediction["available"],
        risk_level=prediction["risk_level"],
        risk_score=prediction["risk_score"],
        score_type=prediction["score_type"],
        assessment_basis=prediction["assessment_basis"],
        decision_threshold=prediction.get("decision_threshold"),

        # Detailed evidence generation will be added later.
        signals=[e.description for e in evidence],
        evidence=evidence,

        # We do not claim a calibrated confidence value.
        confidence=None,

        data_quality_status=prediction["data_quality_status"],
        data_completeness=prediction["data_completeness"],
        available_features=prediction["available_features"],
        total_features=prediction["total_features"],
        missing_features=prediction["missing_features"],
        limitations=prediction["limitations"] + [SYNTHETIC_NOTE],
    )

    return result
