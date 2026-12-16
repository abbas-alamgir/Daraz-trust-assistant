# Review Analysis (NLP) Module: Presentation Notes

Owner must be able to explain every section below without reading it. Fill the `[fill: ...]`
blanks from your own script outputs before presenting.

## 1. What the module does
Given a product's reviews, it flags reviews that look **suspicious** (not "fake": no ground truth
exists on Daraz) and says why. Inputs: review text, rating, date. Outputs: a suspicion score per
review plus evidence (similar wording, same-day burst, style, rating/text mismatch).

## 2. Concepts in plain words
- **TF-IDF:** turns text into numbers. A word scores high if it is frequent in this review but rare
  across all reviews. Words in pairs (bigrams) capture phrases like "highly recommended".
- **Cosine similarity:** angle between two review vectors; 1 = same wording, 0 = nothing shared.
  Character n-grams (2-4 letters) make it robust to Roman Urdu spellings (acha/achha/accha).
- **Sentence embeddings:** a multilingual neural model maps a review to 384 numbers so reviews with
  similar *meaning* are close, even across English/Roman Urdu. Used for similarity and clustering.
- **Classifiers:** Naive Bayes (word-probability model), Logistic Regression (weighted word sum),
  Linear SVM (best separating line), Random Forest (many decision trees voting), Gradient
  Boosting / XGBoost (trees corrected one after another), MLP (small neural network).
- **Clustering:** K-Means (k groups), DBSCAN (dense groups, rest = noise). Finds groups of
  near-identical reviews without labels.
- **Metrics:** precision (flagged that were truly suspicious), recall (suspicious that were found),
  F1 (balance), ROC-AUC (ranking quality, 0.5 = chance), PR-AUC (better when classes are unequal).
- **Leakage-safe splits:** near-duplicate reviews stay in one split; leave-one-product-out on Daraz.
- **McNemar test:** are two models' mistakes different by more than chance?
- **Bootstrap CI:** resample the test set 1000 times to show the uncertainty of an AUC.

## 3. Why these choices
- Linear models on TF-IDF are the standard strong baseline for text; trees/MLP run on a 300-dim
  SVD of TF-IDF so they stay fast. Comparing families shows whether complexity helps.
- Tuning only on validation; the test set is used once.
- Daraz labels come from rules (signals A-F), so models using the same signals are partly
  circular. We report text-only and signal results separately and say so.

## 4. Code walkthrough (files in `ml/`)
| File | Role |
|---|---|
| `load_public_reviews.py` | read Kaggle CSV, map CG=1 / OR=0, drop duplicates |
| `make_splits.py` | near-duplicate groups via TF-IDF cosine >= 0.90, group-aware 71/14/14 split |
| `review_baseline.py` | TF-IDF + Logistic Regression vs majority class; saves the model |
| `review_models.py` | 7 classifiers, tuning, test set, McNemar, learning curve, Daraz transfer |
| `review_daraz_eval.py` | Daraz signals (similarity, timing, mismatch, style), 4-way comparison, ablation |
| `review_embeddings.py` | multilingual embeddings, near-duplicate comparison, clustering, classifiers |

## 5. Results (real numbers from our runs)
- Public data, baseline TF-IDF + LR: validation F1 0.925, ROC-AUC 0.98 (majority class F1 0.00).
- Classifier comparison (public test set, used once): tuned Linear SVM best, F1 0.946, ROC-AUC 0.987;
  tuned Logistic Regression 0.943; MLP 0.921; Naive Bayes 0.919; Gradient Boosting 0.912;
  XGBoost 0.907; Random Forest 0.880. Simple linear models on TF-IDF beat the complex models
  (which ran on a 300-dim SVD of TF-IDF, so some information is lost: say this caveat).
  McNemar, tuned SVM vs default Logistic Regression: 131 vs 39 one-sided wins, p < 0.0001, so
  tuning helped; SVM vs tuned LR (0.946 vs 0.943) is a tiny difference we do not claim.
  Learning curve: validation F1 0.851 at 5% of the data rising to 0.925 at 100%, still climbing.
- **High public F1 does not predict Daraz performance:** every model scores only 0.58-0.68 ROC-AUC
  on Daraz (Naive Bayes 0.677, Random Forest 0.612, Logistic Regression 0.589, SVM 0.585, MLP 0.585,
  Gradient Boosting 0.585, XGBoost 0.582) despite F1 0.88-0.95 on the public test set.
- **Transfer to Daraz (public model, no Daraz training): ROC-AUC 0.579 (95% CI 0.49-0.68), recall
  0.10.** Roman Urdu AUC 0.464. The public "fake" reviews are machine-written; Daraz suspicious
  reviews are fluent praise, so the model misses them.
- Daraz leave-one-product-out (200 labeled, 40 suspicious): rule signals 0.765, Daraz-trained TF-IDF
  0.771, public model + signals 0.755 (intervals overlap, no clear winner).
- Ablation: removing style features cost 0.10 AUC, timing 0.037, similarity 0.034; removing
  rating/sentiment mismatch *improved* AUC by 0.036 (our lexicon is noisy).
- Embeddings (multilingual MiniLM) did not beat the simple signals: embeddings only AUC 0.701,
  signals with embedding similarity 0.749, signals with TF-IDF similarity 0.765, embeddings + signals
  0.765 (all intervals overlap). Near-duplicate detection, embedding vs TF-IDF: [fill: AUC pair from
  section 2 of the review_embeddings.py output].
- Clustering: K-Means k=6 (silhouette 0.186, weak structure). Two clusters hold 46% and 39%
  suspicious reviews versus 20% overall (about 2x enrichment); DBSCAN labels 195 of 308 reviews as
  noise, so near-identical groups are rare.
- Annotator agreement: [fill: Cohen's kappa once the second labeler's sheet is processed].

## 6. Limitations (say these before the examiner does)
- Only 40 suspicious Daraz reviews (5 in Roman Urdu); wide confidence intervals.
- Labels are human judgments from rules, not confirmed fraud; partly circular with our signals.
- Public dataset is English, mostly books/media, machine-generated fakes; domain gap measured above.
- Sentiment lexicon is small; relative dates are approximate; Urdu script almost absent.
- Seller/listing modules use synthetic data (separate notes).

## 7. Likely viva questions
1. **Why not just use the Kaggle model?** It scored near chance on Daraz (AUC 0.58): different
   language, domain and kind of fake.
2. **Why F1 and AUC, not accuracy?** Suspicious reviews are rare, so accuracy rewards predicting
   "genuine" for everything (the majority baseline already gets 78-80% on Daraz).
3. **What is data leakage and how did you avoid it?** Near-duplicates in train and test inflate
   scores; we group them into one split, fit TF-IDF only on training data, tune on validation only.
4. **Why leave-one-product-out?** Reviews of one product share vocabulary and style; this tests on
   unseen products.
5. **How does TF-IDF + Logistic Regression work?** TF-IDF weights words; LR learns one weight per
   word and squashes the sum into a probability; positive weights push toward "suspicious".
6. **Why is your Daraz AUC not higher?** Few labels, labels from similar rules, hard cases that
   read like normal praise; we report intervals rather than overclaiming.
7. **Why call them "suspicious"?** No ground truth; flagged reviews need human judgment.
8. **Why did simple models beat XGBoost and the neural net?** Text is high-dimensional and
   sparse, where linear models on TF-IDF are very strong; the complex models ran on a compressed
   300-dim version, and the dataset has clear word-level cues.
9. **What would you do with more time?** Collect more labeled reviews with two annotators, fine-tune
   a multilingual transformer, better Roman Urdu sentiment, reviewer-level features.

## Update after Piece 7: compare with trivial baselines
The Daraz sample contains only 1-, 2- and 5-star reviews and every suspicious review is 5-star. A rule "5 stars =
suspicious" scores AUC 0.766 on all 200 labeled reviews (higher than the served 0.740), and on 5-star reviews only a
rule "shorter = more suspicious" matches the served model (0.784). Say this in the report and see
`docs/notes_weak_supervision.md`. Next data collection: include 3- and 4-star reviews and long suspicious ones.

