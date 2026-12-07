
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from backend.app.schemas import SellerIn, SellerResult
from backend.app.services.seller_service import analyze_seller


# Create the FastAPI application.
app = FastAPI(
    title="Daraz Trust Assistant",
    version="0.1.0",
)


# Development CORS configuration.
# We will restrict allowed origins when integrating the extension.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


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
