# Trust Engine (Piece 9): Presentation Notes

Owner must be able to explain every section without reading it. Numbers come from `python ml/trust_engine_eval.py` (tables
`docs/trust_engine_*.csv`, figure `docs/figures/trust_engine_eval.png`). **The engine is a documented decision rule, not a
validated model: there is no listing labeled "bad overall". The simulation below tests the combination logic, not real-world
accuracy.**

## 1. What it does
`POST /api/v1/analyze` runs the four modules (seller, reviews, listing, reviewer network) on one product page and returns a
`TrustReport`: an overall score, a level, each module's contribution, ranked evidence, a plain-language summary and limitations.

## 2. Design (every choice is an assumption; say so)
1. **Common concern scale.** Module scores mean different things (seller = model probability, listing = anomaly percentile,
   reviews = share of reviews flagged, graph = share of reviewers in flagged groups). Each is mapped to a 0-1 *concern* with a
   piecewise-linear map through (0,0), (alert level, 0.5), (1,1). Alert levels: seller = its decision threshold (0.48);
   listing = its threshold percentile (0.92); reviews = the model's measured false-alarm rate 0.19 + 0.15 = 0.34 (a clean
   product still has about 19% of its reviews flagged); graph = 0.10 (assumed).
2. **Weights.** Equal (0.25 each): nothing in our data supports preferring a module. Each weight is multiplied by the module's
   **reliability** (seller/listing: data completeness; reviews: reviews analysed / 30, capped at 1; graph: 1) and renormalised over
   the modules that are available. **A missing module is never treated as low risk.**
3. **Score** = weighted mean of the available concerns.
4. **Escalation.** A mean can hide one severe signal, so if any module's concern is >= 0.8 the level is at least "Moderate risk"
   (score floor 0.25) and the report names the modules.
5. **Levels.** < 0.25 Low, < 0.5 Moderate, < 0.75 High, otherwise Very high. If reliable information is under 40% the answer is
   "Insufficient evidence", except that a strong alarm still gives "Moderate risk (limited information)", capped at 0.49:
   a warning, never more than Moderate from thin evidence. (A first version let one module alone produce "Very high risk"; it
   overclaimed, so I capped it.)
6. **Evidence.** Module evidence is merged and ranked by severity, then by the module's contribution, data gaps last. Evidence
   that *lowers* risk is never "high" severity (this was a bug: protective seller factors used to rank first).
7. **Wording.** Summary is a template, never says "fake"; always "unusual patterns, not proof of fraud".

## 3. Scenarios through the real modules (`docs/trust_engine_scenarios.csv`)
| case | assessment | score | strong alarm from |
|---|---|---|---|
| clean | Low risk | 0.13 | none |
| bad seller only | Moderate risk | 0.35 | none |
| manipulated reviews only | Moderate risk | 0.33 | reviews |
| odd listing only | Moderate risk | 0.32 | listing |
| suspicious everything (with ring in store) | Very high risk | 0.90 | reviews, listing, reviewer network |
| product page only | Insufficient evidence | 0.19 | none (25% of information) |
Payloads: `docs/demo_requests/*.json` (for the ring case run `python ml/seed_graph_store.py --demo-ring` first).

## 4. Simulation (4,000 listings; 30% bad; each module involved in a bad listing with probability 0.6)
Module outputs are drawn from what each module produced on its own held-out data (seller test scores, listing test percentiles,
per-review leave-one-product-out scores). **The graph module's outputs are stylised** (no real rings exist). Whether a module
is available follows assumed rates (seller 0.8, reviews 0.8, listing 0.9, graph 0.5).

| rule | AUC | recall at 10% false alarms |
|---|---|---|
| Seller only | 0.619 | 0.389 |
| Reviews only | 0.605 | 0.334 |
| Max concern | 0.915 | 0.847 |
| Noisy-OR | 0.888 | 0.774 |
| Weighted mean | 0.909 | 0.795 |
| **Trust engine (mean + escalation)** | **0.909** | **0.795** |

- Combining beats any single module because a bad listing only shows up in some modules (partly by construction).
- **"Max concern" did as well as or better than the engine here** (recall 0.85 vs 0.80). It wins when problems sit in one module
  (involvement 0.3: AUC 0.837 vs 0.814) and ties when they are broad (0.9: 0.980 vs 0.982). I kept the mean because it spreads
  responsibility across modules, gives per-module contributions that add up to the score, and does not let one noisy module set the
  score alone; the escalation rule covers the strong-single-signal case. This is a judgment, not something the data proves.
- AUC by modules available (engine): 1 module 0.75, 2: 0.85, 3: 0.92, 4: 0.97. More data helps a lot.
- **Operating points of the levels** (listings with enough information; 13.3% end as "Insufficient evidence"):
  Moderate or higher flags 87.5% of bad listings and 15.8% of good ones (precision 0.72); High or higher flags 39.9% of bad and about
  0% of good (precision 0.998); Very high flags 6%. So "Moderate" means "worth a look", "High" is the alarm.
- **Weights matter little:** across 1,000 random weight sets around equal weights the engine AUC stays between 0.875 and 0.910
  (5th percentile 0.892); the best random set gains at most 0.001 over equal weights; extreme weights (70% on one module) give
  0.854-0.885. About 8.5% of listings change level under random weights, none by more than one level.

## 5. Reviewer-network store (why the graph module can appear in a demo)
A single product page cannot show a ring, so each analysis adds the reviewers it saw to a small SQLite store
(`data/processed/graph_store.sqlite3`); the graph module then looks at the neighbourhood of the current product.
- Reviewer ids are stored only as **keyed hashes** (HMAC-SHA256, random secret in a key file next to the database, never committed).
  Stored: hashed reviewer, product id, first-seen date. No text, ratings or user data. Capped at 200,000 pairs.
- `DARAZ_GRAPH_INGEST=0` switches ingestion off; `DARAZ_GRAPH_STORE` moves the file.
- If the store fails, the analysis still works and the graph module reports unavailable.
- Demo data: `python ml/seed_graph_store.py --daraz --demo-ring` (the ring is **synthetic**: accounts ring0-ring7).

## 6. Limitations to state
- No end-to-end validation: modules are validated on synthetic data (seller, listing, network) or a 200-review sample (reviews).
- Equal weights and the alert levels are assumptions; the simulation shows they are not fragile, not that they are right.
- Simulation assumptions (30% bad, involvement 0.6, availability rates, stylised graph outputs) set the numbers.
- Module errors are assumed independent in the simulation; correlated errors would hurt combination.
- The store grows only from pages users visit; the graph module is blank until enough multi-product data accumulates.

## 7. Files
| File | Role |
|---|---|
| `backend/app/services/trust_engine.py` | concern scale, weights, escalation, levels, summary, evidence ranking (pure logic) |
| `backend/app/services/analysis_service.py` | runs all modules, builds the `TrustReport` |
| `backend/app/services/graph_store.py` | hashed reviewer-product store |
| `backend/app/demo_cases.py`, `docs/demo_requests/` | shared test/demo payloads |
| `ml/trust_engine_eval.py` | scenarios, simulation, sensitivity |
| `backend/tests/test_trust_engine.py` | 19 tests |
