# Graph Analysis (Piece 8): Presentation Notes

Owner must be able to explain every section without reading it. Numbers come from `python ml/graph_analysis.py`
(about 30 seconds; tables `docs/graph_*.csv`, figures `docs/figures/graph_*.png`).
**Ring detection was tuned and tested on SYNTHETIC graphs only. The real Daraz data is too sparse to test it.**

## 1. The question
Fake-review campaigns are often run by groups of accounts that review the same products. Can we find such groups from
the reviewer-product graph, even when each single review looks fine?

## 2. Concepts in plain words
- **Bipartite graph:** two kinds of nodes (reviewers, products); an edge = "this account reviewed this product".
- **Co-review graph:** link two reviewers if they reviewed at least `min_shared` of the same products.
- **Popularity weighting (IDF, like Adamic-Adar):** sharing a product 300 people reviewed is weak evidence (coincidence);
  sharing a rare product is strong. Link weight = sum over shared products of 1/ln(1 + reviewers of that product).
- **Community detection:** split the graph into groups of densely linked nodes. **Louvain** greedily merges nodes to
  maximise *modularity* (how much denser the groups are than chance). **Label propagation:** nodes copy their
  neighbours' group until stable. **Connected components:** just "is there a path".
- **Coordination score of a group:** total link weight inside the group divided by the number of member pairs
  (weighted density). A group is flagged when it has at least 3 members and the score reaches the threshold `tau`.
- **Hard negatives in the benchmark:** *power users* (genuine accounts that review 4-10 products) and *friend groups*
  (3-4 genuine people who bought the same 2 products).

## 3. What the real data shows
308 reviews, 260 reviewers, 23 products. Only **15 reviewers touch 2+ products**; at 2 shared products there are 13
links among 11 reviewers. 19 account-product pairs have several reviews (44 reviews), but the suspicious share among
labeled repeat reviews is 0.27 vs 0.19 for the rest, and the 5-star-only AUC of "repeat review" is 0.50 and of
"products per reviewer" is 0.47: **no relation to the human labels**. Several repeats are months apart and one
account has 5-star and 1-star reviews: the reviewer id may come from Daraz's masked display name, so different people can
share it (unverified: check how `reviewer_hash` was built).

At the chosen setting the method flags **nothing** on the real graph. At the looser setting (2 shared products) it would
flag two groups of 4 and 5 accounts that all reviewed the two or three most-reviewed products (47 and 29 reviewers);
their reviews are mostly labeled genuine (8 genuine, 1 unsure, 1 suspicious; 9 / 7 / 2). That is the false alarm the
stricter setting avoids. Popularity weighting alone does not remove it.

## 4. Benchmark protocol
Synthetic graphs: 1,500 genuine reviewers (about 1.3 products each, chosen by popularity), 45 power users, 8 friend
groups, 6 injected rings. Ring difficulty varies on three axes: **coordination** (share of the ring's 3-6 target products
each member really reviews: 1.0, 0.7, 0.5), **camouflage** (extra random products per member: 0, 2, 5) and **ring size**
(3-5 or 8-15). Every method, baselines included, has its threshold (and graph methods their `min_shared` in {2,3,4})
tuned on 36 validation graphs; 108 test graphs (18 settings x 6 seeds) are used once. Metric: reviewer-level F1
(flagged accounts vs ring members). Catalogue size is an explicit factor (primary 300 products).

**History to disclose.** My first run used 60 products and fixed `min_shared=2` for graph methods while tuning the
baseline. The degree rule won clearly (test F1 0.47 vs Louvain 0.21; greedy modularity 0.19, label propagation 0.17,
components 0.04). That comparison was unfair and the catalogue unrealistically dense (every reviewer picks among 60
products), so I tuned all methods equally and made catalogue size a factor. The conclusion reversed.

## 5. Results (test graphs, primary benchmark)
| Method | F1 | precision | recall | ring recall* |
|---|---|---|---|---|
| Degree (products per reviewer >= 4) | 0.475 | 0.364 | 0.736 | n/a |
| Co-review neighbours (no community detection) | 0.528 | 0.526 | 0.563 | n/a |
| Connected components (IDF) | 0.486 | 0.628 | 0.438 | 0.36 |
| Label propagation (IDF) | 0.612 | 0.761 | 0.570 | 0.52 |
| Louvain, no popularity weighting | 0.620 | 0.648 | 0.644 | 0.57 |
| **Louvain (IDF), min_shared 3, tau 0.3 (served)** | **0.662** | **0.716** | **0.662** | **0.59** |

*share of rings with at least 70% of their members inside one flagged group. Paired bootstrap over test graphs
(difference in F1): Louvain (IDF) beats degree by +0.187 (0.143 to 0.229), co-review neighbours by +0.134
(0.107 to 0.162), and Louvain without popularity weighting by +0.042 (0.028 to 0.057). Validation F1 was 0.855, so
expect a lower number on harder rings than the validation set had.

**Where it works and where it breaks (Louvain F1)**
| ring size, coordination | camouflage 0 | 2 | 5 |
|---|---|---|---|
| large, 1.0 | 1.00 | 0.97 | 0.86 |
| large, 0.7 | 0.81 | 0.77 | 0.76 |
| large, 0.5 | 0.36 | 0.57 | 0.60 |
| small, 1.0 | 0.92 | 0.90 | 0.74 |
| small, 0.7 | 0.47 | 0.71 | 0.72 |
| small, 0.5 | 0.15 | 0.22 | 0.38 |

Weakly coordinated rings (members review only half the targets) are mostly missed, and in the hardest cells the plain
degree rule is actually better (e.g. large, 0.5, camouflage 5: 0.71 vs 0.60), because camouflage adds reviews and
raises degree. **False positives:** 0.09% of ordinary genuine reviewers (145 of 162,000) but **16.6% of power users**
(807 of 4,860). Friend groups were never flagged (0 of 3,024): they share only 2 products and the chosen setting needs 3,
so groups buying 3+ products together would be flagged.

**Catalogue size** (mid difficulty, 6 graphs each, parameters from the 300-product tuning; F1 degree / neighbours /
Louvain): 60 products 0.58 / 0.56 / 0.67; 300 products 0.58 / 0.66 / 0.79; 1,500 products 0.59 / 0.67 / 0.77.
The advantage over degree holds at all three sizes but is smallest in the dense catalogue; only 6 graphs per cell.

## 6. API
`POST /api/v1/analyze/graph` is stateless: send `edges` = (hashed reviewer id, product id) per review and optionally
`focus_product_id`. It returns flagged groups, repeat reviewers, evidence and limitations. The risk score is the share of
the focus product's reviewers who sit in flagged groups. **A single product page gives a star graph, so the extension
alone gets `available: false` ("no ring check possible", a data gap, not low risk).** Ring detection needs reviews of
several products with reviewer ids, i.e. a store that accumulates data or a crawl: decide this before phase 9.
Safety: reviewer ids must already be hashes; at most 10,000 edges per request; products with over 300 multi-product
reviewers are skipped when linking (the pair count grows with the square of the number).

## 7. Limitations to state
- Synthetic benchmark; generator choices (ring shapes, Zipf popularity, 8 friend groups) shape the numbers.
- No real rings were found or tested; the real graph has 15 multi-product reviewers.
- Reviewer id uniqueness is unverified (masked names may collide).
- The benchmark's ring members review 3-6 common targets by design; real rings may be stealthier.
- Parameters were chosen on validation graphs of one catalogue size; catalogue-size results come from 6 graphs per cell.

## 8. Files
| File | Role |
|---|---|
| `backend/app/services/graph_analysis.py` | co-review graph, Louvain/LPA/components, scores (shared by experiments and API) |
| `backend/app/services/graph_service.py` | API logic and evidence |
| `backend/app/models/graph_params.json` | chosen method and thresholds (written by the experiment) |
| `ml/graph_analysis.py` | real-graph description, synthetic benchmark, tuning, tests, figures |
| `backend/tests/test_graph_api.py` | 9 tests |
