# Team Handover (read this first)

Course: CS351 AI, semester project. Deliverables are due in Week 14; the guideline assigns
7 of 15 marks to AI methodology, experiments and the live demo, 3 to the report, 5 to the
presentation. Marks can differ per member (commits, viva, demo understanding).

## 1. Where the project stands

| Piece | Status | Where |
|---|---|---|
| 1. Environment, schemas, FastAPI skeleton | done | `backend/app/` |
| 2. Data: generators, public review loader, labeling guide | done | `ml/`, `docs/labeling_guide.md` |
| 3. EDA + leakage-safe splits | done | `ml/eda_*.py`, `ml/make_splits.py` |
| 4. Review module (NLP) | **not started** | |
| 5. Seller module | **not started** | |
| 6. Listing anomaly module | **not started** | |
| 7-9. Weak labels, graph, trust engine + explanations | **not started** | |
| 10-11. Full API, Chrome extension | **not started** | |
| 12-13. Evaluation chapter, report, slides | **not started** | |

No model has been trained yet, so there are no results to quote. Do not claim any.

## 2. Ownership (fill in names; this matches the submitted proposal)

| Owner | Focus | Modules |
|---|---|---|
| __________ | Review analysis (NLP) | Piece 4 |
| __________ | Seller and listing anomaly modules | Pieces 5, 6 |
| __________ | Backend, Chrome extension, trust engine, documentation | Pieces 9-11 |

Each owner must be able to explain, in the viva, every line of their module, why each
algorithm was chosen, how it was evaluated and where it fails. Write your own notes in
`docs/notes_<module>.md` as you go (what it does, concepts, results, limitations, likely
viva questions).

## 3. First tasks for everyone (about 1 hour)

1. Follow `README.md` (Python 3.12, venv, `pip install -r requirements.txt`).
2. Download the Kaggle review dataset into `data/raw/` (README, "Data setup").
3. Run `.\scripts\run_pipeline.ps1` and confirm every step finishes.
4. Open `docs/figures/` and read the printed results in `docs/run_logs/`.
5. Check you can start the backend and see `/docs`.

## 4. Starting tasks per owner (before module code arrives)

**Review analysis owner**
- Study: bag of words, TF-IDF, cosine similarity, precision/recall/F1, confusion matrix.
- Read `docs/run_logs/eda_reviews.txt`: note the word-count shortcut AUC and the top words per
  class, and write 5 sentences on what they mean in `docs/notes_reviews.md`.
- Start collecting Daraz reviews (all members help) into `data/raw/daraz_reviews_template.csv`
  following the labeling guide. Target: about 20 products x 30 reviews, two labelers on 100
  shared reviews for Cohen's kappa.

**Seller and listing owner**
- Study: class imbalance, Random Forest, gradient boosting, Isolation Forest, outliers vs fraud.
- Read `eda_sellers.txt` and `eda_products.txt`; explain which features separate the classes
  and why the synthetic data cannot prove real-world performance (`docs/notes_sellers.md`).
- Hand-check 10 real Daraz seller pages and 10 product price groups to validate features.

**Backend / extension / trust engine owner**
- Study: REST APIs, pydantic validation, Chrome Manifest V3 (content script, popup).
- Build the extension skeleton: `extension/manifest.json`, a content script that reads product
  name, price, seller and visible reviews from a Daraz page, and a popup that calls
  `POST /api/v1/analyze` with a hard-coded sample. Use `backend/app/schemas.py` as the contract.
- Keep the experiment log (`docs/experiment_log.md`) and the report outline up to date.

## 5. Git workflow (so everyone has visible commits)

One-time: accept the GitHub collaborator invite, then clone (README, Setup step 2).

Every work session:
```
git checkout main
git pull
git checkout -b yourname/short-topic        # e.g. sara/review-baseline
# ... work, run code ...
git add <files you changed>
git commit -m "Clear message: what and why"
git push -u origin yourname/short-topic
```
Then open a Pull Request on GitHub and ask one teammate to review and merge. Rules:
- Commit your own work under your own name (`git config user.name`, `git config user.email`).
- Never commit `venv/`, `data/raw/`, `data/processed/`, models, passwords or API keys.
- Never edit another owner's module without telling them; changes to `backend/app/schemas.py`
  need agreement from everybody (it is the shared contract).
- After each experiment, add one row to `docs/experiment_log.md` (date, module, experiment,
  result, notes).

## 6. Rules that protect the grade

- Call results "suspicious", not "fake". Synthetic seller/listing results are a proof of
  concept only; say so in the report and slides.
- Every model needs a baseline and a comparison table (guideline requirement).
- Never tune on the test split. Never fit TF-IDF/scalers/SMOTE on val or test rows.
- Cite datasets, libraries and papers; disclose generative-AI assistance.
- Collect Daraz data at small scale, by permitted access only; store no reviewer names.

## 7. Continuing with an AI assistant

Paste `README.md` and this file into your own Claude conversation first, then say which
module you own. Ask it to explain each concept and each file of your module until you can
explain it without looking, and to quiz you with viva questions.
