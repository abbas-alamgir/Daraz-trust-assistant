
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


class ReviewBatchIn(BaseModel):
    """Reviews of ONE product (similarity and same-day signals are computed within this batch)."""
    reviews: List[ReviewIn] = Field(default_factory=list, max_length=500)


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
    # Crossed-out "was" price shown next to the discount (used for the claimed discount).
    original_price: Optional[float] = Field(default=None, ge=0)
    rating: Optional[float] = Field(default=None, ge=0, le=5)

    # Number of lines in the specification table.
    spec_count: Optional[int] = Field(default=None, ge=0)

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

    # False = analyse but do NOT remember the (hashed) reviewer ids in the reviewer-network store.
    remember_reviewers: bool = True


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

    # Per-review model scores (same order as the input), for highlighting in the extension.
    review_scores: List[float] = Field(default_factory=list)

    # Batch-level evidence and warnings.
    evidence: List[Evidence] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)

    confidence: Optional[float] = None


# ---------------- PRODUCT ANALYSIS ----------------


class ProductResult(BaseModel):
    module: str = "product_analysis"
    available: bool = True

    risk_level: Optional[str] = None
    risk_score: Optional[float] = None

    # Describes what the score represents (an anomaly percentile, NOT a probability of fraud).
    score_type: Optional[str] = None
    assessment_basis: Optional[str] = None
    decision_threshold: Optional[float] = None

    signals: List[str] = Field(
        default_factory=list
    )
    evidence: List[Evidence] = Field(default_factory=list)

    # Data quality information (same meaning as in SellerResult).
    data_quality_status: Optional[str] = None
    data_completeness: Optional[float] = None
    available_features: Optional[int] = None
    total_features: Optional[int] = None
    missing_features: List[str] = Field(default_factory=list)

    limitations: List[str] = Field(default_factory=list)


# ---------------- GRAPH ANALYSIS ----------------


class GraphEdge(BaseModel):
    """One review: which account (already hashed, never a name) reviewed which product."""
    reviewer_id: str = Field(min_length=1, max_length=128)
    product_id: str = Field(min_length=1, max_length=256)


class GraphIn(BaseModel):
    edges: List[GraphEdge] = Field(default_factory=list, max_length=10000)

    # If given, the risk score is the share of THIS product's reviewers who sit inside flagged groups.
    focus_product_id: Optional[str] = Field(default=None, max_length=256)


class FlaggedCommunity(BaseModel):
    size: int
    coordination_score: float
    members: List[str] = Field(default_factory=list)
    shared_products: List[str] = Field(default_factory=list)


class RepeatReviewer(BaseModel):
    reviewer_id: str
    product_id: str
    reviews: int


class GraphResult(BaseModel):
    module: str = "graph_analysis"

    # False = no ring assessment possible (too little multi-product data); repeat reviews are still reported.
    available: bool = True
    ring_check_possible: bool = False

    risk_score: Optional[float] = None
    n_reviews: int = 0
    n_reviewers: int = 0
    n_products: int = 0
    multi_product_reviewers: int = 0

    flagged_communities: List[FlaggedCommunity] = Field(default_factory=list)
    repeat_reviewers: List[RepeatReviewer] = Field(default_factory=list)
    evidence: List[Evidence] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)


# ---------------- FINAL TRUST REPORT ----------------


class ModuleContribution(BaseModel):
    module: str                       # seller | reviews | product | graph
    available: bool
    concern: Optional[float] = None   # 0-1; 0.5 = the module's own alert level
    reliability: float = 0.0          # 0-1 how much data the module had
    weight: float = 0.0               # share of the final score after reweighting over available modules
    contribution: Optional[float] = None  # weight x concern: how much of the overall score this module supplies
    note: Optional[str] = None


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
    graph: Optional[GraphResult] = None

    # How the overall score was built, and a short plain-language summary.
    module_contributions: List[ModuleContribution] = Field(default_factory=list)
    summary: str = ""
    escalation: Optional[str] = None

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
