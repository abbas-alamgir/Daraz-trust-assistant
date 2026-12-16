
import os

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse, RedirectResponse

from backend.app.schemas import AnalyzeRequest, GraphIn, GraphResult, ProductIn, ProductResult, ReviewBatchIn, ReviewResult, SellerIn, SellerResult
from backend.app.schemas import TrustReport
from backend.app.services.analysis_service import analyze_all
from backend.app.services.graph_service import analyze_graph
from backend.app.services.product_service import analyze_product
from backend.app.services.review_service import analyze_reviews
from backend.app.services.seller_service import analyze_seller


# Create the FastAPI application.
app = FastAPI(
    title="Daraz Trust Assistant",
    version="0.1.0",
)


# SECURITY of a local API.
# The browser extension calls this API from its background worker, which is allowed by its own host permissions and
# needs NO cross-origin (CORS) access. So CORS is closed by default: a web page you visit cannot read answers from, or
# send data to, this API. (Set DARAZ_CORS_ORIGINS="http://example" only if you really need it.)
# Host allow-list: blocks DNS-rebinding attacks, where a hostile site points its own name at 127.0.0.1.
# Size limit: refuses huge bodies.
ALLOWED_HOSTS = [h.strip() for h in os.environ.get("DARAZ_ALLOWED_HOSTS", "127.0.0.1,localhost,testserver").split(",") if h.strip()]
CORS_ORIGINS = [o.strip() for o in os.environ.get("DARAZ_CORS_ORIGINS", "").split(",") if o.strip()]
MAX_BODY_BYTES = 3_000_000

app.add_middleware(TrustedHostMiddleware, allowed_hosts=ALLOWED_HOSTS)
if CORS_ORIGINS:
    app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["GET", "POST"], allow_headers=["Content-Type"])


@app.middleware("http")
async def limit_body_size(request: Request, call_next):
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > MAX_BODY_BYTES:
        return JSONResponse({"detail": "Request body too large."}, status_code=413)
    return await call_next(request)


# The bare address has no page of its own: send people to the interactive API page.
@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


# Health-check endpoint.
@app.get("/api/v1/health")
def health():
    return {"status": "ok"}


# Seller risk analysis endpoint.
@app.post(
    "/api/v1/analyze/seller",
    response_model=SellerResult,
)
def analyze_seller_endpoint(seller: SellerIn):

    try:
        # Send the validated seller data to the seller service.
        result = analyze_seller(seller)

        return result

    except ValueError as error:
        # Return a client error if the input contains invalid values.
        raise HTTPException(
            status_code=422,
            detail=str(error),
        )


# Review analysis endpoint (reviews of ONE product).
@app.post(
    "/api/v1/analyze/reviews",
    response_model=ReviewResult,
)
def analyze_reviews_endpoint(batch: ReviewBatchIn):
    return analyze_reviews(batch)


# Listing (product) anomaly endpoint.
@app.post(
    "/api/v1/analyze/product",
    response_model=ProductResult,
)
def analyze_product_endpoint(product: ProductIn):
    return analyze_product(product)


# Reviewer-product graph (review ring) endpoint.
@app.post(
    "/api/v1/analyze/graph",
    response_model=GraphResult,
)
def analyze_graph_endpoint(graph: GraphIn):
    return analyze_graph(graph)


# Full analysis: runs every module and returns the explained trust report.
@app.post(
    "/api/v1/analyze",
    response_model=TrustReport,
)
def analyze_endpoint(request: AnalyzeRequest):
    return analyze_all(request)
