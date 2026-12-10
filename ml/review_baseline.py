

from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, average_precision_score,
                             f1_score, precision_score, recall_score, roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs" / "figures"
MODELS = ROOT / "ml" / "saved_models"
FIG.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(ROOT / "data" / "processed" / "reviews_split.csv")
train, val = df[df["split"] == "train"], df[df["split"] == "val"]
print(f"train={len(train)}  val={len(val)}")

# Fit the vectorizer on TRAIN text only (no leakage)
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.9, sublinear_tf=True)
X_tr = vec.fit_transform(train["text"])
X_va = vec.transform(val["text"])
y_tr, y_va = train["label"].values, val["label"].values
print("TF-IDF features:", X_tr.shape[1])


def scores(name, y_true, y_pred, y_score):
    return {
        "model": name,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_score),
        "pr_auc": average_precision_score(y_true, y_score),
    }


results = []

# Trivial baseline: always predicts the majority class
dummy = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
results.append(scores("Majority class", y_va, dummy.predict(X_va), dummy.predict_proba(X_va)[:, 1]))

# Main baseline
lr = LogisticRegression(max_iter=1000, C=1.0)
lr.fit(X_tr, y_tr)
pred = lr.predict(X_va)
prob = lr.predict_proba(X_va)[:, 1]
results.append(scores("TF-IDF + Logistic Regression", y_va, pred, prob))

table = pd.DataFrame(results).set_index("model").round(4)
print("\nValidation results:\n", table.to_string())

ConfusionMatrixDisplay.from_predictions(
    y_va, pred, display_labels=["genuine (OR)", "computer-generated (CG)"], cmap="Blues")
plt.title("TF-IDF + LR (validation)")
plt.tight_layout()
plt.savefig(FIG / "review_baseline_confusion.png", dpi=150)
plt.close()

# Most influential words (what the model learned)
names = np.array(vec.get_feature_names_out())
order = np.argsort(lr.coef_[0])
print("\nWords pushing toward genuine (OR):", list(names[order[:15]]))
print("Words pushing toward computer-generated (CG):", list(names[order[-15:][::-1]]))

# Some mistakes to read by eye (error analysis)
wrong = val.assign(pred=pred, prob_cg=prob.round(3))[pred != y_va]
print(f"\nMisclassified: {len(wrong)} of {len(val)}. Examples:")
print(wrong[["text", "label", "pred", "prob_cg"]].head(5).to_string(max_colwidth=90))

joblib.dump({"vectorizer": vec, "model": lr}, MODELS / "review_tfidf_lr.joblib")
table.to_csv(ROOT / "docs" / "review_baseline_results.csv")
print("\nSaved model, confusion matrix figure and results table.")