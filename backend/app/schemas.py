from datetime import datetime
from typing import Dict, List, Optional
from pydantic import BaseModel, Field


# ---------- Input (what the extension sends) ----------

class ReviewIn(BaseModel):
    rating: int = Field(ge=1, le=5)
    text: str = Field(default="", max_length=3000)
    timestamp: Optional[datetime] = None
    reviewer_id: Optional[str] = Field(default=None, max_length=100)


class SellerIn(BaseModel):
    external_id: Optional[str] = Field(default=None, max_length=100)
    name: str = Field(max_length=200)
    rating: Optional[float] = Field(default=None, ge=0, le=5)
    positive_rating_pct: Optional[float] = Field(default=None, ge=0, le=100)
    product_count: Optional[int] = Field(default=None, ge=0)
    review_count: Optional[int] = Field(default=None, ge=0)
    rating_distribution: Optional[Dict[str, int]] = None  # {"1": n, ..., "5": n}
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
    image_urls: List[str] = Field(default_factory=list, max_length=20)
    comparable_prices: List[float] = Field(default_factory=list, max_length=100)


class AnalyzeRequest(BaseModel):
    product: ProductIn
    seller: Optional[SellerIn] = None
    reviews: List[ReviewIn] = Field(default_factory=list, max_length=500)


# ---------- Output (what each module returns) ----------

class Evidence(BaseModel):
    module: str
    signal_name: str
    description: str
    severity: str  # "low" | "medium" | "high"


class SellerResult(BaseModel):
    module: str = "seller_analysis"
    available: bool = True
    risk_level: Optional[str] = None
    risk_score: Optional[float] = None
    signals: List[str] = []
    confidence: Optional[float] = None
    missing_features: List[str] = []


class ReviewResult(BaseModel):
    module: str = "review_analysis"
    available: bool = True
    total_reviews_analyzed: int = 0
    potentially_suspicious: int = 0
    suspicious_percentage: float = 0.0
    risk_score: Optional[float] = None
    signals: List[str] = []
    suspicious_review_indices: List[int] = []
    confidence: Optional[float] = None


class ProductResult(BaseModel):
    module: str = "product_analysis"
    available: bool = True
    risk_level: Optional[str] = None
    risk_score: Optional[float] = None
    signals: List[str] = []


class TrustReport(BaseModel):
    analysis_id: str
    overall_risk_score: Optional[float] = None
    assessment: str  # Low / Moderate / High / Very high risk / Insufficient evidence
    information_completeness: float  # 0..1
    seller: SellerResult
    reviews: ReviewResult
    product: ProductResult
    evidence: List[Evidence]
    limitations: List[str]
    model_version: str
    analyzed_at: datetime