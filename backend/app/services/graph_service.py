"""Graph (review ring) service. Stateless: the caller sends (reviewer, product) pairs, it returns flagged groups.

A browser extension that sees only one product page sends a single-product graph: no ring check is possible then
(it reports that as a data gap, not as low risk). Ring detection needs reviews of several products with reviewer ids.
"""
from backend.app.schemas import Evidence, FlaggedCommunity, GraphIn, GraphResult, RepeatReviewer
from backend.app.services import graph_analysis as GA

PARAMS = GA.load_params()

LIMITATIONS = [
    "Tuned only on a synthetic benchmark (F1 about 0.66 on test graphs); real Daraz data had almost no multi-product reviewers.",
    "Works on coordinated groups that reviewed several of the same products; weakly coordinated or small rings are often missed, "
    "and about 1 in 6 genuine 'power users' (accounts that review many products) were wrongly flagged in the benchmark.",
    "A reviewer id derived from a masked display name is not unique: different people can share it, which creates false links.",
    "Popular products are skipped or down-weighted on purpose; a flagged group is a lead for a human, not proof of fraud.",
]


def analyze_graph(g_in: GraphIn) -> GraphResult:
    edges = [(e.reviewer_id, e.product_id) for e in g_in.edges]
    if not edges:
        return GraphResult(available=False, limitations=["No reviews were sent."] + LIMITATIONS)

    comms, by_rev, by_prod, graph = GA.scored_communities(
        edges, PARAMS["method"], PARAMS["idf"], PARAMS["min_shared"], PARAMS["min_community"], PARAMS["seed"])
    n_multi = sum(len(p) >= 2 for p in by_rev.values())
    eligible = sum(len(p) >= PARAMS["min_shared"] for p in by_rev.values())
    possible = eligible >= PARAMS["min_community"]
    repeats = [RepeatReviewer(reviewer_id=r, product_id=p, reviews=n) for r, p, n in GA.repeat_reviews(edges)[:20]]

    result = dict(n_reviews=len(edges), n_reviewers=len(by_rev), n_products=len(by_prod), multi_product_reviewers=n_multi,
                  repeat_reviewers=repeats, limitations=list(LIMITATIONS))
    evidence = []
    if repeats:
        evidence.append(Evidence(
            module="graph_analysis", signal_name="repeat_reviews", severity="low",
            description=f"[observed] {len(repeats)} account(s) posted several reviews on the same product. "
                        "On our labeled Daraz sample this was not linked to suspicious reviews, so it is context only."))
    if graph.graph.get("skipped_products"):
        result["limitations"].append(f"{len(graph.graph['skipped_products'])} very popular product(s) were not used to link reviewers.")

    if not possible:
        evidence.append(Evidence(
            module="graph_analysis", signal_name="no_ring_check", severity="low",
            description=f"[data gap] Ring detection needs at least {PARAMS['min_community']} accounts that each reviewed "
                        f"{PARAMS['min_shared']}+ of the products sent; only {eligible} found. Not treated as evidence of low or high risk."))
        return GraphResult(available=False, ring_check_possible=False, evidence=evidence, **result)

    flagged = sorted([(c, s) for c, s in comms if s >= PARAMS["tau"]], key=lambda t: -t[1])
    members = set().union(*[c for c, _ in flagged]) if flagged else set()
    pool = by_prod.get(g_in.focus_product_id, set()) if g_in.focus_product_id else set(by_rev)
    risk = len(pool & members) / len(pool) if pool else None

    for c, s in flagged[:3]:
        sp = GA.shared_products(c, by_rev)
        evidence.append(Evidence(
            module="graph_analysis", signal_name="coordinated_group", severity="high" if len(c) >= 8 or s >= 1.0 else "medium",
            description=f"[observed] {len(c)} accounts reviewed {len(sp)} of the same products together "
                        f"(coordination score {s:.2f}, threshold {PARAMS['tau']}). A lead for human review, not proof."))
    if g_in.focus_product_id and g_in.focus_product_id not in by_prod:
        evidence.append(Evidence(module="graph_analysis", signal_name="focus_product_missing", severity="low",
                                 description="[data gap] The focus product does not appear in the reviews sent; risk is computed over all accounts."))
        risk = len(members) / len(by_rev)

    return GraphResult(
        available=True, ring_check_possible=True, risk_score=round(risk, 4) if risk is not None else None,
        flagged_communities=[FlaggedCommunity(size=len(c), coordination_score=round(s, 3), members=sorted(c)[:50],
                                              shared_products=[str(p) for p, _ in GA.shared_products(c, by_rev)][:20])
                             for c, s in flagged[:20]],
        evidence=evidence, **result)
