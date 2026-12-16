# Product (Listing Anomaly) Module: Presentation Notes

Owner must be able to explain every section below without reading it. All numbers come from
`python ml/product_models.py` (tables in `docs/product_*.csv`, figures in `docs/figures/product_*.png`).
**The data is synthetic: every result is a proof of concept, not evidence about real Daraz listings.**

## 1. What the module does
Given one listing (price, the crossed-out original price, comparable listings' prices, number of
specification lines, description, images) it says **how unusual the listing looks** compared with typical
listings. Output: an anomaly percentile (0-1), a level (`below_threshold` / `elevated_concern` /
`insufficient_evidence`), and evidence. It does NOT say "fraud": cheap genuine clearance sales also look unusual.

## 2. Concepts in plain words
- **Anomaly detection:** learn what normal listings look like WITHOUT labels, flag what does not fit.
  Labels are only used to compare methods and tune settings.
- **Robust z-score:** distance from the middle price, measured in "typical spreads" (median and MAD, so one
  extreme price does not distort it). **IQR fence:** flag below Q1 - 1.5 x IQR. These are the non-AI baselines.
- **Isolation Forest:** random trees that cut the data; unusual points are separated from the rest in few cuts.
- **Local Outlier Factor (LOF):** compares a point's local density with its neighbours'. Weak when anomalies
  form their own dense group (see section 5).
- **One-Class SVM:** draws a boundary around normal data. **Elliptic Envelope:** fits a robust bell-shaped
  cloud; far from it = anomalous (Mahalanobis distance).
- **Autoencoder:** a small neural network that squeezes the 7 features through a narrow middle layer and tries
  to rebuild them; listings it rebuilds badly are unusual. (sklearn `MLPRegressor`, no PyTorch needed.)
- **Perceptual hash (dHash):** 64-bit fingerprint of a picture that survives resizing and compression; copies of
  the same photo differ in few bits (Hamming distance).
- **Precision@K, PR-AUC, FPR:** when only 8% of listings are anomalous, accuracy is useless; precision/recall,
  PR-AUC and false-positive rate show what a buyer would experience.

## 3. Why these choices
- **Leave-one-out comparables:** each listing is compared with the OTHER listings of its group, exactly what the
  extension can send (`comparable_prices`). No listing sees itself, so no leakage.
- **Group-aware split:** comparable groups never straddle train/val/test (`make_splits.py`).
- **Unsupervised fit, labels only for tuning:** matches deployment (no labels exist for real listings).
  Two supervised models are shown only as a ceiling ("what labels would buy").
- **Test set used once.** Thresholds are chosen on validation (best F1).
- **Serving rule:** validation has ~50 anomalies, so PR-AUC differences under 0.02 count as ties; among ties the
  simplest/cheapest detector is served (Isolation Forest).
- **Missing data:** unknown values are NaN, replaced by the training median, and listed as data gaps; with under
  40% of the 7 features present the module answers `insufficient_evidence`.

## 4. Code walkthrough
| File | Role |
|---|---|
| `backend/app/services/product_features.py` | the 7 features; used by training AND the API |
| `backend/app/services/product_detectors.py` | 5 detectors behind one interface + median-impute/scale wrapper |
| `ml/product_models.py` | features, baselines, tuning, test, per-kind, ablation, robustness, figures, saves model |
| `ml/product_image_hash_demo.py` + `backend/app/services/image_hash.py` | dHash and its experiment |
| `ml/product_real_check.py` | scores a few hand-collected real Daraz listings with the served model |
| `backend/app/services/product_service.py` | API logic: score, percentile, evidence, data gaps |
| `backend/tests/test_product_api.py` | 9 tests |

## 5. Results (test split, threshold from validation)
| Model | ROC-AUC | PR-AUC | F1 | False-positive rate |
|---|---|---|---|---|
| Rule: price below comparables | 0.806 | 0.716 | 0.786 | 0.000 |
| Rule: robust z-score | 0.831 | 0.550 | 0.444 | 0.008 |
| Rule: IQR fence | 0.808 | 0.612 | 0.621 | 0.015 |
| **Isolation Forest (served)** | **0.983** | **0.925** | **0.846** | **0.015** |
| Local Outlier Factor (k=1000) | 0.983 | 0.908 | 0.814 | 0.027 |
| One-Class SVM | 0.969 | 0.813 | 0.724 | 0.051 |
| Elliptic Envelope | 0.984 | 0.928 | 0.851 | 0.012 |
| Autoencoder | 0.826 | 0.468 | 0.511 | 0.027 |
| Supervised Random Forest (reference) | 0.998 | 0.982 | 0.932 | 0.007 |

Isolation Forest test ROC-AUC 0.983 (95% bootstrap CI 0.959-0.997). By kind: 100% of fake-low-price listings
flagged, 61% of misleading-description listings, only 4% of legit-discount listings (the hard negatives) and
1.4% of normal ones.

**Findings to be able to explain**
1. **LOF fails at small k (validation PR-AUC 0.13 at k=20, 0.87 at k=600+).** The ~158 fake listings in training
   form their own dense group, so each looks "normal" to a neighbour count below the group's size. Local-density
   methods need k larger than the anomaly cluster.
2. **The autoencoder is weak (0.83).** It is trained on contaminated data (8% anomalies, all similar), so it
   learns to rebuild them too. Fixes to try: train on trimmed data, tighter bottleneck. Reported as is.
3. **Price is not needed in this synthetic data.** Ablation (validation): removing price changes PR-AUC by
   +0.012 and images by +0.023 (noise level); removing specs+description costs -0.313 and the discount -0.050.
   The generator gives fake listings thin, repetitive descriptions, so content alone separates them. Whether
   price matters for REAL listings cannot be learned from this data.
4. **Robustness:** test ROC-AUC 0.983 with nothing hidden, 0.963 at 20%, 0.926 at 40%, 0.860 at 60% of values hidden.
5. **Image hashing (generated images):** distance <= 10 finds 98.9% of edited copies; on easy "different" images
   0% false matches, on hard white-background images 1.4%. The easy result reflects my generated images,
   not real photos. The backend never downloads image URLs (SSRF risk), so hashing is not wired to the API yet.

## 6. Limitations to state
- Synthetic data; labels are generated from the same features, so near-perfect scores are expected.
- Anomaly is not fraud (clearance sales, new brands, niche products).
- The text-based `repeat_ratio` for live pages is our own definition, not validated on real pages.
- Risk score is an anomaly percentile, not a probability. The "model-derived" evidence shows how unusual the
  listing would look if only one group of details differed from typical; it is not a causal claim.
- Real-data check (`ml/product_real_check.py`) needs hand-collected listings: [fill: groups, listings, flagged,
  how many you agree with, after you run it].
