# Weak Supervision (Piece 7): Presentation Notes

Owner must be able to explain every section without reading it. Numbers come from `python ml/weak_supervision.py`
(tables `docs/weak_supervision_*.csv`, figures `docs/figures/weak_supervision_*.png`) and `ml/save_review_model.py`.
Data: 200 human-labeled Daraz reviews (160 genuine, 40 suspicious), 108 "unsure", 23 products. Tiny: read every
number with its interval.

## 1. The question
We have few human labels. Can **labeling functions** (cheap rules), **self-training** and **label propagation** use
the 108 unlabeled ("unsure") reviews and our rules to beat plain supervised learning?

## 2. Concepts in plain words
- **Weak supervision:** instead of labeling by hand, write many cheap rules that each vote on some reviews; combine the
  votes into training labels. Noisy but free.
- **Labeling function (LF):** one rule that votes suspicious, genuine or abstains (`ml/labeling_functions.py`). Ours
  implement guide signals A (near-duplicate), B (rating vs text), C (generic/short), D (same-day burst),
  E (promotional wording) and G (specific detail = genuine). Signal F (unrelated text) is not implemented.
- **Label model:** combines LF votes. (1) the guide's own rule (two or more suspicious signals = suspicious);
  (2) vote score; (3) **EM / Dawid-Skene model** (the idea behind Snorkel): learns each LF's reliability from how the
  LFs agree, with no human labels, and outputs P(suspicious).
- **Self-training:** train, label the unlabeled reviews the model is confident about (probability >= threshold), add
  them, repeat. **Label propagation (spreading):** build a nearest-neighbour graph of all reviews and let known labels
  flow to similar unlabeled ones (transductive: the held-out reviews are in the graph, labels hidden).
- **LOPO:** leave-one-product-out. **Bootstrap over products:** resample products, not reviews, because reviews of one
  product are not independent. **Paired:** methods compared on the same resamples.

## 3. Protocol (set before looking at results)
Leave-one-product-out. Primary metric: ROC-AUC on **5-star-only** reviews (75 genuine, 40 suspicious). Reason below.
LF thresholds were fixed from the guide, not tuned on human labels. Two views: **S** = the 8 signals the API uses;
**T** = text only (character TF-IDF). Stated expectation: little or no gain at full labels, possible gain when labels
are scarce.

## 4. Findings
**F1. Our sample has a shortcut, and the shipped review model had not been compared with it.** Only 1-, 2- and 5-star
reviews were collected and every suspicious review is 5-star. So "5 stars = suspicious" scores AUC 0.766 on all 200,
above the served model (0.740). On 5-star reviews only, the served model scores 0.784, and so does a rule that just
says "shorter review = more suspicious". The review module is therefore **not yet shown to beat a length rule**.
`save_review_model.py` now prints these baselines and the API's `limitations` say so.

**F2. LF quality (full table in `weak_supervision_lf_table.csv`).**

| LF | coverage of 308 | agrees with human label |
|---|---|---|
| A near-duplicate | 3.9% | 100% (4 reviews) |
| B rating/text mismatch | 22.7% | **26%** (39) |
| C generic/short | 7.8% | 100% (13) |
| D same-day burst | 5.5% | 100% (5) |
| E promotional | 11.4% | 62% (16) |
| G specific detail (genuine) | 20.8% | 87% (39) |
| H low-star (rating shortcut, excluded) | 38.0% | 100% (85) |

B is worse than guessing (base rate of suspicious is 20%): my small word list misreads low-star Roman Urdu complaints.
Rules are precise but cover few reviews. H is "right" only because of the sample artifact (F1), so it is kept out.
Agreement is partly circular: humans applied the same signals.

**F3. Rule-based label models score best, but this is partly circular.** On 5-star reviews: vote score AUC 0.877, EM
posterior 0.882, versus 0.784 (signals) and 0.806 (text) for models trained on human labels. The human labels were made
with these rules, so this shows how faithfully the rules copy the guide, not how well they find real fraud.
Adding the rating shortcut LF raises the EM score on all 200 reviews (0.853 to 0.903) but lowers it on 5-star reviews
(0.882 to 0.815): an inflated number on the wrong subset.

**F4. Weak labels help when human labels are scarce, and the benefit fades.** Mean 5-star AUC of supervised vs
supervised + weak labels (4 random draws per size):

| human labels | 15 | 30 | 60 | 120 | all (190) |
|---|---|---|---|---|---|
| signals, supervised | 0.666 | 0.648 | 0.690 | 0.761 | 0.784 |
| signals, + weak | 0.809 | 0.804 | 0.819 | 0.828 | 0.813 |
| text, supervised | 0.601 | 0.581 | 0.674 | 0.773 | 0.806 |
| text, + weak | 0.739 | 0.727 | 0.741 | 0.780 | 0.796 |

With all labels the change is +0.029 (signals, interval -0.013 to +0.077) and -0.009 (text): **not demonstrated**.
The weak labels inject the guide's rules, which is why they matter most when labels are few.

**F5. A text model trained on rule labels alone (no human labels) reaches AUC 0.733** on 5-star reviews (supervised
text: 0.806). Only 67 of 308 reviews get a rule label (30 suspicious, 37 genuine).

**F6. Self-training did nothing useful.** At the 0.8 confidence bar the text model labeled **zero** unlabeled reviews
(identical to supervised). At 0.6 it added about 74 pseudo-labels and changed AUC by -0.016. For signals: +0.009
(interval -0.001 to +0.021) and -0.016.

**F7. Label spreading was worse than supervised** (signals 0.548, text 0.755). Eight mostly discrete signals, or
SVD of character n-grams of 308 short reviews, give no useful neighbourhood structure, and the unlabeled pool is
"unsure" by definition.

**F8. The EM label model first failed, and so did my first weak-label cut-off.** Plain EM collapsed to "everything is
genuine" (same learned value for every LF). Fix: a prior that an LF fires more often on its own class (fixed, not tuned).
Then the fixed cut-offs 0.7 / 0.3 labeled all 308 reviews genuine because the posterior ranks well but is never high
(its estimated class prior sits at the 2% floor I allowed, versus 13-20% in the data, and no posterior exceeds 0.23). I replaced them with the EM's own estimated prior.
Both changes were made after seeing failures, so say so.

## 5. Decision
No method shows a gain whose 95% interval excludes zero at full labels, so **the served review model is unchanged**.
Weak labels are worth using if the team labels fewer reviews than planned; the learning curve is the evidence.
Option for later: serve a transparent rule score; not done because it cannot be validated with these circular labels.

## 6. Limitations to state
- 40 suspicious reviews, 22 labeled products: intervals are wide (5-star AUC of the supervised models: 0.64-0.91).
- LFs and human labels share the same guide (circular). Nothing here measures real-world fraud.
- Unlabeled pool = "unsure" reviews, which are ambiguous and mostly 5-star: harder than real unlabeled data would be.
- Sample has only 1-, 2- and 5-star reviews, all suspicious reviews are 5-star; collect 3-4 star reviews before the
  final evaluation.
- Learning curve: 4 random draws per size; differences under about 0.03 are noise.
- Signal F (unrelated text) has no LF.

## 7. Files
| File | Role |
|---|---|
| `ml/labeling_functions.py` | context features, 6 LFs + 1 shortcut LF, guide rule, vote score, EM label model |
| `ml/weak_supervision.py` | LF analysis, label models, LOPO experiments, learning curve, figures |
| `ml/save_review_model.py` | now also prints rating-only and length-only baselines and 5-star AUC |
