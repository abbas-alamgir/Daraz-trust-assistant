
from datetime import datetime
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


# ============================================================
# INPUT SCHEMAS
# What the Chrome extension sends to the FastAPI backend
# ============================================================


class ReviewIn(BaseModel):
    rating: int = Field(ge=1, le=5)
    text: str = Field(default="", max_length=3000)
    timestamp: Optional[datetime] = None
    reviewer_id: Optional[str] = Field(default=None, max_length=100)


class SellerIn(BaseModel):
    external_id: Optional[str] = Field(default=None, max_length=100)
    name: str = Field(max_length=200)

    rating: Optional[float] = Field(default=None, ge=0, le=5)
    positive_rating_pct: Optional[float] = Field(
        default=None, ge=0, le=100
    )

    product_count: Optional[int] = Field(default=None, ge=0)
    review_count: Optional[int] = Field(default=None, ge=0)

    # Example: {"1": 10, "2": 5, "3": 20, "4": 30, "5": 100}
    rating_distribution: Optional[Dict[str, int]] = None

    account_age_days: Optional[int] = Field(default=None, ge=0)


class ProductIn(BaseModel):
    marketplace: str = Field(default="daraz", max_length=30)
    external_id: Optional[str] = Field(default=None, max_length=100)

    name: str = Field(max_length=500)
    url: str = Field(max_length=1000)

    price: Optional[float] = Field(default=None, ge=0)
    rating: Optional[float] = Field(default=None, ge=0, le=5)

    description: Optional[str] = Field(default=None, max_length=10000)
    category: Optional[str] = Field(default=None, max_length=200)

    image_urls: List[str] = Field(
        default_factory=list,
        max_length=20
    )

    comparable_prices: List[float] = Field(
        default_factory=list,
        max_length=100
    )


class AnalyzeRequest(BaseModel):
    product: ProductIn
    seller: Optional[SellerIn] = None

    reviews: List[ReviewIn] = Field(
        default_factory=list,
        max_length=500
    )


# ============================================================
# OUTPUT SCHEMAS
# What the backend analysis modules return
# ============================================================


class Evidence(BaseModel):
    module: str
    signal_name: str
    description: str

    # Expected values: low, medium, high
    severity: str


# ---------------- SELLER ANALYSIS ----------------


class SellerResult(BaseModel):
    # Identifies the analysis module.
    module: str = "seller_analysis"

    # False when no meaningful model assessment is possible.
    available: bool = True

    # Seller risk assessment.
    risk_level: Optional[str] = None
    risk_score: Optional[float] = None

    # Describes what the score represents.
    score_type: Optional[str] = None
    assessment_basis: Optional[str] = None
    decision_threshold: Optional[float] = None

    # Signals explaining the assessment.
    signals: List[str] = Field(default_factory=list)
    evidence: List[Evidence] = Field(default_factory=list)

    # Model confidence is separate from data completeness.
    confidence: Optional[float] = None

    # Data quality information.
    data_quality_status: Optional[str] = None
    data_completeness: Optional[float] = None
    available_features: Optional[int] = None
    total_features: Optional[int] = None

    missing_features: List[str] = Field(
        default_factory=list
    )

    # Warnings and limitations.
    limitations: List[str] = Field(
        default_factory=list
    )


# ---------------- REVIEW ANALYSIS ----------------


class ReviewResult(BaseModel):
    module: str = "review_analysis"
    available: bool = True

    total_reviews_analyzed: int = 0
    potentially_suspicious: int = 0
    suspicious_percentage: float = 0.0

    risk_score: Optional[float] = None

    signals: List[str] = Field(
        default_factory=list
    )

    suspicious_review_indices: List[int] = Field(
        default_factory=list
    )

    confidence: Optional[float] = None


# ---------------- PRODUCT ANALYSIS ----------------


class ProductResult(BaseModel):
    module: str = "product_analysis"
    available: bool = True

    risk_level: Optional[str] = None
    risk_score: Optional[float] = None

    signals: List[str] = Field(
        default_factory=list
    )


# ---------------- FINAL TRUST REPORT ----------------


class TrustReport(BaseModel):
    analysis_id: str

    overall_risk_score: Optional[float] = None

    # Examples:
    # Low risk, Moderate risk, High risk,
    # Very high risk, Insufficient evidence
    assessment: str

    # Overall availability of information (0 to 1).
    information_completeness: float

    # Individual module results.
    seller: SellerResult
    reviews: ReviewResult
    product: ProductResult

    # Evidence supporting the final assessment.
    evidence: List[Evidence] = Field(
        default_factory=list
    )

    # Overall report limitations.
    limitations: List[str] = Field(
        default_factory=list
    )

    model_version: str
    analyzed_at: datetime
