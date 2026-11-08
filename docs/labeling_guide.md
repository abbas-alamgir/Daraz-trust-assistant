# Daraz Review Labeling Guide

## Privacy and collection rules
- Collect only: rating, review text, review date, helpful votes, has-images flag.
- NEVER store reviewer names. Store a hash only (reviewer_hash).
- Read Daraz's terms first. Collect small amounts by hand or via our extension on
  pages we open ourselves. No crawlers, no bypassing protections.
- Target: 20 products x ~30 reviews. Mix categories and include some cheap,
  suspiciously priced items and some well-known sellers.

## Classes
- genuine: reads like a real buyer, mentions specifics (delivery, size, defect, use).
- suspicious: matches at least TWO signals below.
- unsure: not enough evidence. These rows are excluded from training/testing.

## Suspicious signals (write the signal letters in label_reason)
A. Near-duplicate wording of another review on the same or another product
B. Five stars but text complains about the product (or one star with praise)
C. Generic text with no product detail ("nice product", "good", "best seller")
D. Many reviews from the same product within minutes or the same day
E. Heavy promotional wording, repeated phrases
F. Text unrelated to the product

## Two-labeler process
Two people label the same 100 reviews independently. We compute Cohen's kappa
(inter-annotator agreement) and report it. Disagreements get resolved by discussion
and the rule is refined.

## Rules
- One unusual signal alone is NOT enough. Short reviews are not automatically fake.
- Roman Urdu and mixed-language reviews are valid; judge them by the same signals.
- Call the class "suspicious", never "fake", in the report.