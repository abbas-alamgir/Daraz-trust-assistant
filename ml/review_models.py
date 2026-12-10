"""Piece 4, steps 2 and 5: classifier comparison, tuning, final test evaluation, Daraz transfer.

Public Kaggle data, leakage-safe splits from make_splits.py:
  1. fit every model on TRAIN, compare on VALIDATION
  2. tune the linear models on VALIDATION (small grids)
  3. evaluate ONCE on TEST, McNemar test vs the baseline
  4. apply every model to the labeled Daraz reviews (transfer test)
Linear models + Naive Bayes use the full TF-IDF; tree/boosting/MLP models use a 300-dim SVD of it.
"""
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.dummy import DummyClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None
    print("Note: xgboost not installed (pip install xgboost); skipping it.")

warnings.filterwarnings("ignore")
SEED = 42
ROOT = Path(__file__).resolve().parents[1]
FIG, MODELS = ROOT / "docs" / "figures", ROOT / "ml" / "saved_models"
DARAZ = ROOT / "data" / "raw" / "daraz_reviews_final_merged_labeled.csv"
FIG.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(ROOT / "data" / "processed" / "reviews_split.csv")
tr, va, te = (df[df["split"] == s] for s in ("train", "val", "test"))
y_tr, y_va, y_te = tr["label"].values, va["label"].values, te["label"].values
print(f"train={len(tr)} val={len(va)} test={len(te)}")

vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.9, sublinear_tf=True)
X = {"train": vec.fit_transform(tr["text"]), "val": vec.transform(va["text"]), "test": vec.transform(te["text"])}
svd = TruncatedSVD(n_components=min(300, X["train"].shape[1] - 1), random_state=SEED).fit(X["train"])
Z = {k: svd.transform(v) for k, v in X.items()}
FEATS = {"tfidf": X, "svd": Z}


def score_of(m, A):
    return m.predict_proba(A)[:, 1] if hasattr(m, "predict_proba") else m.decision_function(A)


def evaluate(m, A, y):
    p, s = m.predict(A), score_of(m, A)
    return {"accuracy": accuracy_score(y, p), "precision": precision_score(y, p, zero_division=0),
            "recall": recall_score(y, p), "f1": f1_score(y, p),
            "roc_auc": roc_auc_score(y, s), "pr_auc": average_precision_score(y, s)}


def fit(name, model, fs):
    t = time.time()
    model.fit(FEATS[fs]["train"], y_tr)
    return model, round(time.time() - t, 1)


def make_others():
    out = {
        "Random Forest": (RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=SEED), "svd"),
        "Gradient Boosting": (HistGradientBoostingClassifier(max_iter=200, random_state=SEED), "svd"),
        "MLP (neural net)": (MLPClassifier(hidden_layer_sizes=(128,), early_stopping=True, max_iter=200,
                                           random_state=SEED), "svd"),
    }
    if XGBClassifier is not None:
        out["XGBoost"] = (XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, n_jobs=-1,
                                        random_state=SEED, eval_metric="logloss"), "svd")
    return out


# ---------------------------------------------------------------- 1. default models on VALIDATION
default = {
    "Majority class": (DummyClassifier(strategy="most_frequent"), "tfidf"),
    "Naive Bayes": (MultinomialNB(alpha=0.1), "tfidf"),
    "Logistic Regression": (LogisticRegression(C=1.0, max_iter=1000), "tfidf"),
    "Linear SVM": (LinearSVC(C=0.5), "tfidf"),
    **make_others(),
}
fitted, times, rows = {}, {}, []
for name, (m, fs) in default.items():
    m, secs = fit(name, m, fs)
    fitted[name], times[name] = (m, fs), secs
    rows.append({"model": name, **evaluate(m, FEATS[fs]["val"], y_va), "train_s": secs})
val_table = pd.DataFrame(rows).set_index("model").round(4)
print("\n1) Validation results, default settings:\n", val_table.to_string())

# ---------------------------------------------------------------- 2. tuning on VALIDATION
GRIDS = {
    "Naive Bayes": ("alpha", [0.03, 0.1, 0.3, 1.0], lambda v: MultinomialNB(alpha=v)),
    "Logistic Regression": ("C", [0.3, 1, 3, 10], lambda v: LogisticRegression(C=v, max_iter=1000)),
    "Linear SVM": ("C", [0.05, 0.1, 0.5, 1.0], lambda v: LinearSVC(C=v)),
}
final = {"Majority class": fitted["Majority class"]}
print("\n2) Tuning (validation F1):")
for name, (pname, vals, factory) in GRIDS.items():
    res = []
    for v in vals:
        m = factory(v).fit(X["train"], y_tr)
        res.append((f1_score(y_va, m.predict(X["val"])), v, m))
    best = max(res, key=lambda r: r[0])
    print(f"  {name:20s} " + "  ".join(f"{pname}={r[1]}:{r[0]:.4f}" for r in res) + f"   -> best {pname}={best[1]}")
    final[name + " (tuned)"] = (best[2], "tfidf")
for name in ("Random Forest", "Gradient Boosting", "MLP (neural net)", "XGBoost"):
    if name in fitted:
        final[name] = fitted[name]

# ---------------------------------------------------------------- 3. TEST (used once)
rows, preds = [], {}
for name, (m, fs) in final.items():
    r = evaluate(m, FEATS[fs]["test"], y_te)
    preds[name] = m.predict(FEATS[fs]["test"])
    rows.append({"model": name, **r})
test_table = pd.DataFrame(rows).set_index("model").round(4)
print("\n3) TEST results (evaluated once):\n", test_table.to_string())

real = test_table.drop(index="Majority class")
best_name = real["f1"].idxmax()
base_pred, best_pred = fitted["Logistic Regression"][0].predict(X["test"]), preds[best_name]
b = int(((base_pred == y_te) & (best_pred != y_te)).sum())
c = int(((base_pred != y_te) & (best_pred == y_te)).sum())
p = binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
print(f"\nBest on test: {best_name}. McNemar vs default Logistic Regression: "
      f"baseline-only-correct={b}, best-only-correct={c}, p={p:.4f} "
      f"({'significant' if p < 0.05 else 'not significant'} at 0.05)")

bm, bfs = final[best_name]
ConfusionMatrixDisplay.from_predictions(y_te, best_pred, display_labels=["genuine", "computer-generated"],
                                        cmap="Blues")
plt.title(f"{best_name} (test)")
plt.tight_layout(); plt.savefig(FIG / "review_best_confusion_test.png", dpi=150); plt.close()

plt.figure(figsize=(6, 5))
for name, (m, fs) in final.items():
    if name == "Majority class":
        continue
    fpr, tpr, _ = roc_curve(y_te, score_of(m, FEATS[fs]["test"]))
    plt.plot(fpr, tpr, label=name)
plt.plot([0, 1], [0, 1], "k--", lw=0.8); plt.legend(fontsize=7)
plt.xlabel("False positive rate"); plt.ylabel("True positive rate"); plt.title("Public test set: ROC")
plt.tight_layout(); plt.savefig(FIG / "review_models_roc_test.png", dpi=150); plt.close()

# learning curve (how much does more data help?)
fr, f1s = [0.05, 0.1, 0.25, 0.5, 1.0], []
rng = np.random.default_rng(SEED)
for f in fr:
    idx = rng.choice(len(y_tr), int(len(y_tr) * f), replace=False)
    m = LogisticRegression(C=1.0, max_iter=1000).fit(X["train"][idx], y_tr[idx])
    f1s.append(f1_score(y_va, m.predict(X["val"])))
plt.figure(figsize=(5, 4)); plt.plot([f * 100 for f in fr], f1s, "o-")
plt.xlabel("% of training data"); plt.ylabel("validation F1"); plt.title("Learning curve (LR)")
plt.tight_layout(); plt.savefig(FIG / "review_learning_curve.png", dpi=150); plt.close()
print("\nLearning curve (val F1):", {f"{int(f*100)}%": round(s, 3) for f, s in zip(fr, f1s)})

# ---------------------------------------------------------------- 4. Daraz transfer
if DARAZ.exists():
    dz = pd.read_csv(DARAZ, encoding="utf-8-sig")
    dz = dz[dz["label"].isin(["genuine", "suspicious"])]
    yd = (dz["label"] == "suspicious").values.astype(int)
    Xd = vec.transform(dz["review_text"].fillna("").astype(str))
    Zd = svd.transform(Xd)
    print(f"\n4) Transfer to Daraz ({len(dz)} labeled reviews, {yd.sum()} suspicious): ROC-AUC")
    t_rows = []
    for name, (m, fs) in final.items():
        if name == "Majority class":
            continue
        A = Xd if fs == "tfidf" else Zd
        t_rows.append({"model": name, "public_test_f1": test_table.loc[name, "f1"],
                       "daraz_roc_auc": round(roc_auc_score(yd, score_of(m, A)), 3)})
    t_table = pd.DataFrame(t_rows).set_index("model")
    print(t_table.to_string())
    t_table.to_csv(ROOT / "docs" / "review_models_transfer.csv")

joblib.dump({"vectorizer": vec, "svd": svd, "model": bm, "features": bfs, "name": best_name},
            MODELS / "review_best_public.joblib")
val_table.to_csv(ROOT / "docs" / "review_models_val.csv")
test_table.to_csv(ROOT / "docs" / "review_models_test.csv")
print("\nSaved tables to docs/, figures to docs/figures/, best model to ml/saved_models/")
