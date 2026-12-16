"""Reviewer-product graph analysis: find groups of accounts that review the same products together (review rings).

Idea. Build a bipartite graph (reviewer - product). Two reviewers who both reviewed 2 or more of the same products are
linked in a "co-review" graph; the link is weighted so that sharing a very popular product counts for little
(popular products collect many unrelated reviewers by coincidence, like the Adamic-Adar / IDF idea). A community
detection algorithm (Louvain) splits the co-review graph into groups; a group is "coordinated" when its members are
densely linked to each other.

IMPORTANT limits (see docs/notes_graph.md): tuned only on a SYNTHETIC benchmark; real Daraz data holds almost no
multi-product reviewers; a reviewer id derived from a masked display name is not unique, so collisions create false links.
Reviewer ids must already be hashes: never send names.
"""
import json
import math
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import networkx as nx

PARAMS_PATH = Path(__file__).resolve().parents[1] / "models" / "graph_params.json"
DEFAULTS = {"method": "louvain", "idf": True, "min_shared": 3, "min_community": 3, "tau": 0.3, "seed": 42}
# A product with more multi-product reviewers than this is skipped when linking reviewers: its link weight is tiny anyway
# (popular = low information) and the pair count grows with the square of the number, which a caller could abuse.
MAX_PRODUCT_SIZE = 300


def load_params() -> dict:
    p = dict(DEFAULTS)
    if PARAMS_PATH.exists():
        p.update(json.loads(PARAMS_PATH.read_text()))
    return p


def index_edges(edges: Iterable[Tuple[str, str]]):
    """edges: (reviewer, product) pairs, one per review (repeats allowed). Returns reviewer->products, product->reviewers."""
    by_rev, by_prod = defaultdict(set), defaultdict(set)
    for r, p in edges:
        by_rev[r].add(p)
        by_prod[p].add(r)
    return by_rev, by_prod


def coreview_graph(by_rev, by_prod, min_shared: int = 2, idf: bool = True, max_product_size: int = MAX_PRODUCT_SIZE) -> nx.Graph:
    """Reviewers linked when they share >= min_shared products. Link weight = sum over shared products of
    1/ln(1+popularity) when idf (popularity = number of reviewers of the product), else the number of shared products."""
    multi = {r for r, ps in by_rev.items() if len(ps) >= min_shared}  # a reviewer with fewer products cannot qualify
    count, weight, skipped = defaultdict(int), defaultdict(float), []
    for p, rs in by_prod.items():
        w = 1.0 / math.log(1 + len(rs)) if idf else 1.0
        members = rs & multi
        if len(members) > max_product_size:
            skipped.append(p)
            continue
        for a, b in combinations(sorted(members), 2):
            count[(a, b)] += 1
            weight[(a, b)] += w
    g = nx.Graph()
    g.graph["skipped_products"] = skipped
    for (a, b), c in count.items():
        if c >= min_shared:
            g.add_edge(a, b, weight=weight[(a, b)], shared=c)
    return g


def find_communities(g: nx.Graph, method: str = "louvain", seed: int = 42) -> List[set]:
    if g.number_of_nodes() == 0:
        return []
    if method == "louvain":
        return [set(c) for c in nx.community.louvain_communities(g, weight="weight", seed=seed)]
    if method == "greedy":
        return [set(c) for c in nx.community.greedy_modularity_communities(g, weight="weight")]
    if method == "lpa":
        return [set(c) for c in nx.community.asyn_lpa_communities(g, weight="weight", seed=seed)]
    if method == "components":
        return [set(c) for c in nx.connected_components(g)]
    raise ValueError(method)


def community_score(g: nx.Graph, members: set) -> float:
    """Weighted density: total link weight inside the group divided by the number of member pairs."""
    k = len(members)
    return g.subgraph(members).size(weight="weight") / (k * (k - 1) / 2) if k >= 2 else 0.0


def scored_communities(edges, method="louvain", idf=True, min_shared=2, min_community=3, seed=42):
    """[(members, score)] for every community with at least min_community members, plus the indexes and graph."""
    by_rev, by_prod = index_edges(edges)
    g = coreview_graph(by_rev, by_prod, min_shared, idf)
    comms = [(c, community_score(g, c)) for c in find_communities(g, method, seed) if len(c) >= min_community]
    return comms, by_rev, by_prod, g


def shared_products(members: set, by_rev) -> List[Tuple[str, int]]:
    """Products reviewed by at least half of the members (and by at least 2), most shared first."""
    cnt = defaultdict(int)
    for r in members:
        for p in by_rev[r]:
            cnt[p] += 1
    need = max(2, math.ceil(len(members) / 2))
    return sorted(((p, c) for p, c in cnt.items() if c >= need), key=lambda t: -t[1])


def repeat_reviews(review_edges: Iterable[Tuple[str, str]]) -> List[Tuple[str, str, int]]:
    """(reviewer, product, n) for reviewers with several reviews on the same product."""
    cnt = defaultdict(int)
    for r, p in review_edges:
        cnt[(r, p)] += 1
    return sorted(((r, p, n) for (r, p), n in cnt.items() if n >= 2), key=lambda t: -t[2])
