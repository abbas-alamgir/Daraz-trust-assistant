# Explainability (Piece 9): SHAP and LIME Checks

Numbers come from `python ml/explain_models.py` (tables `docs/explain_*.csv`, figure `docs/figures/explain_seller.png`).
The API explains each module with cheap methods; this script checks them against SHAP and LIME. It is a validation of the
explanations, not a new explanation feature.

## Concepts in plain words
- **SHAP:** splits a prediction into one contribution per feature that adds up exactly to the prediction (based on Shapley
  values from game theory). `TreeExplainer` computes it fast for tree models (Random Forest, Isolation Forest).
- **LIME:** explains ONE prediction by fitting a small linear model to the model's answers on random variations of the input;
  its weights say which features mattered locally. Works on tables and on text (words). Randomness makes it less stable.
- **The API's own explanations:** seller = hide one feature and see how the score moves; listing = show one feature group alone
  and see how unusual the listing looks; reviews = coefficients of a linear model.
- **Deletion test:** replace the features an explanation calls most important by typical values; a faithful explanation makes the
  score drop much more than replacing random features does.

## Results
**Seller (Random Forest, 857 test sellers, 70 flagged).**
- SHAP is exactly additive (base value + contributions = predicted probability, error 5e-15).
- Against the API's hide-one-feature explanation on flagged sellers: Spearman 0.72 (median 0.78), same top feature 63%, top-3
  overlap 70%. Both rank `product_count` first globally (mean |effect| 0.123 SHAP, 0.062 hide-one).
- Deletion test (mean score drop when the k most-raising features are replaced): k=1 SHAP 0.33, API 0.38, random 0.05;
  k=2 0.53 / 0.54 / 0.12; k=3 0.63 / 0.60 / 0.20; k=4 0.71 / 0.66 / 0.27. **Both are far above random.** The test favours the API
  method by construction (it measures exactly the effect of removing a feature), so it does not show the API method is better.

**Listing (Isolation Forest, 644 test listings, 53 flagged).** SHAP total correlates 0.996 with the anomaly score. For flagged
listings the generator knows which feature groups made them anomalous. Both SHAP (summed by group) and the API's "group alone"
explanation named a true cause as the top group in **100%** of flagged fake-low-price (33) and misleading-description (11)
listings; they name the same top group in 94% and 100% of cases; group ranks agree (Spearman 0.93). 9 of the 53 flagged
listings are false alarms and have no ground-truth cause to check.

**Reviews, signals (Logistic Regression), 40 flagged reviews.** LIME matches the exact linear contributions: Spearman 0.98, same
top feature 98%; same top feature with two random seeds 100%. (A linear model is the easy case for LIME.)

**Reviews, text (illustrative only).** A word-level TF-IDF model is weak (leave-one-product-out ROC-AUC 0.75, 0.77 on 5-star
reviews), so `docs/explain_review_text_examples.csv` shows how LIME text works, not findings. It also exposes a limit: a 5-star
review with negative text ("not satisfied bakwas product") is flagged for the wrong words, because a text-only model cannot see
the star rating that the mismatch signal needs.

## What to say
- The explanations the API gives are consistent with SHAP and LIME and beat random on deletion, so keeping the cheap
  methods is justified; SHAP is not added to the live API (more dependencies, same answer).
- Explanations describe the MODEL, not the world: "this feature raised the score" is not "this feature caused fraud".
- Limitations: synthetic seller and listing data; LIME on 40 reviews of a linear model; the text example is a toy.
