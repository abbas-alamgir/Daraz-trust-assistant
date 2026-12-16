"""Runs all analysis modules for one product page and builds the explained TrustReport (POST /api/v1/analyze)."""
import uuid
from datetime import datetime, timezone
from typing import Optional

from backend.app.schemas import (AnalyzeRequest, Evidence, GraphEdge, GraphIn, GraphResult, ModuleContribution,
                                 ProductResult, ReviewBatchIn, ReviewResult, SellerResult, TrustReport)
from backend.app.services import graph_store, trust_engine
from backend.app.services.graph_service import analyze_graph
from backend.app.services.product_service import analyze_product
from backend.app.services.review_service import FALSE_ALARM_RATE, artifact as review_artifact, analyze_reviews
from backend.app.services.seller_predictor import artifact as seller_artifact
from backend.app.services.seller_service import analyze_seller

GRAPH_ANCHOR = 0.10
REVIEW_ANCHOR = min(0.9, FALSE_ALARM_RATE + 0.15)
REVIEWS_FOR_FULL_RELIABILITY = 30

ENGINE_LIMITATIONS = [
    "Module scores come from models validated on synthetic data (seller, listing, reviewer network) or on a small hand-labeled "
    "sample (reviews). No end-to-end validation against confirmed real fraud cases exists.",
    "Module weights are equal by assumption (nothing in our data supports preferring one), scaled by how much data each module "
    "had. A sensitivity study of this choice is in docs/notes_trust_engine.md.",
    "The assessment describes unusual patterns, not proof of fraud or of bad intent.",
]


def _dicts(evidence):
    return [e.model_dump() for e in evidence]


def _graph_result(req: AnalyzeRequest, store) -> GraphResult:
    ids = [r.reviewer_id for r in req.reviews if r.reviewer_id]
    if not ids:
        return GraphResult(available=False, evidence=[Evidence(
            module="graph_analysis", signal_name="no_reviewer_ids", severity="low",
            description="[data gap] No reviewer ids were sent, so reviewer networks cannot be checked. Not treated as low or high risk.")])
    product_id = req.product.external_id or req.product.url
    try:
        store = store or graph_store.GraphStore()
        if req.remember_reviewers and graph_store.ingest_enabled():
            store.add(product_id, ids)
        batch = [(store.hash_id(r), product_id) for r in ids]  # keeps repeats: several reviews by one account
        edges = store.neighbourhood(product_id) + batch
        return analyze_graph(GraphIn(edges=[GraphEdge(reviewer_id=a, product_id=b) for a, b in edges][:10000],
                                     focus_product_id=product_id))
    except Exception as exc:  # a broken store must not break the whole analysis
        return GraphResult(available=False, limitations=[f"Reviewer-network store unavailable ({type(exc).__name__})."])


def analyze_all(req: AnalyzeRequest, store: Optional[graph_store.GraphStore] = None) -> TrustReport:
    seller = analyze_seller(req.seller) if req.seller else SellerResult(
        available=False, risk_level="insufficient_evidence",
        limitations=["No seller information was provided."])
    reviews = analyze_reviews(ReviewBatchIn(reviews=req.reviews))
    product = analyze_product(req.product)
    graph = _graph_result(req, store)

    modules = {
        "seller": {"available": seller.available, "score": seller.risk_score, "anchor": seller.decision_threshold or 0.5,
                   "reliability": seller.data_completeness or 0.0, "evidence": _dicts(seller.evidence)},
        "reviews": {"available": reviews.available, "score": reviews.risk_score, "anchor": REVIEW_ANCHOR,
                    "reliability": min(1.0, reviews.total_reviews_analyzed / REVIEWS_FOR_FULL_RELIABILITY),
                    "evidence": _dicts(reviews.evidence)},
        "product": {"available": product.available, "score": product.risk_score, "anchor": product.decision_threshold or 0.9,
                    "reliability": product.data_completeness or 0.0, "evidence": _dicts(product.evidence)},
        "graph": {"available": graph.available, "score": graph.risk_score, "anchor": GRAPH_ANCHOR, "reliability": 1.0,
                  "evidence": _dicts(graph.evidence)},
    }
    result = trust_engine.combine(modules)

    engine_evidence = []
    if result["escalated"]:
        names = ", ".join(trust_engine.MODULE_NAMES[m].lower() for m in result["escalation_modules"])
        engine_evidence.append({"module": "trust_engine", "signal_name": "strong_alarm", "severity": "high",
                                "description": f"[engine] Strong alarm (concern at least {trust_engine.STRONG_ALARM}) from: {names}. "
                                               "The overall level is at least Moderate."})
    if result["partial"]:
        engine_evidence.append({"module": "trust_engine", "signal_name": "limited_information", "severity": "medium",
                                "description": "[engine] Less than 40% of the reliable information was available; the assessment is limited."})
    evidence = engine_evidence + trust_engine.rank_evidence({k: v["evidence"] for k, v in modules.items()}, result,
                                                            limit=max(0, 10 - len(engine_evidence)))
    limitations = list(ENGINE_LIMITATIONS)
    missing = [trust_engine.MODULE_NAMES[r["module"]] for r in result["rows"] if not r["available"]]
    if missing:
        limitations.append("Not assessed because data was missing (never treated as low risk): " + ", ".join(missing) + ".")

    return TrustReport(
        analysis_id=str(uuid.uuid4()), overall_risk_score=result["score"], assessment=result["level"],
        information_completeness=result["information"], seller=seller, reviews=reviews, product=product, graph=graph,
        module_contributions=[ModuleContribution(
            module=r["module"], available=r["available"], concern=None if r["concern"] is None else round(r["concern"], 4),
            reliability=round(r["reliability"], 4), weight=round(r["weight"], 4),
            contribution=None if r["contribution"] is None else round(r["contribution"], 4), note=r["note"]) for r in result["rows"]],
        summary=trust_engine.summarize(result),
        escalation=", ".join(trust_engine.MODULE_NAMES[m] for m in result["escalation_modules"]) if result["escalated"] else None,
        evidence=[Evidence(**e) for e in evidence], limitations=limitations,
        model_version=(f"trust-engine-1.0 | seller {seller_artifact['model_version']} | reviews {review_artifact['model_version']} | "
                       f"product {product_service_version()} | graph louvain"),
        analyzed_at=datetime.now(timezone.utc))


def product_service_version() -> str:
    from backend.app.services.product_service import artifact
    return artifact["model_version"]
