from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Daraz Trust Assistant", version="0.1.0")

# The Chrome extension calls this API from another origin, so CORS is needed.
# We tighten this later (specific extension ID only) for the security chapter.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/api/v1/health")
def health():
    return {"status": "ok"}