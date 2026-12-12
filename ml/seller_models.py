"""Piece 5: seller risk module (SYNTHETIC data: proof of concept only).

1. Compare 10 models + two non-AI baselines on two feature sets:
     full (12 features, as in the synthetic data) and deployable (10 features the public Daraz page can supply:
     price_deviation and rating_velocity are NOT available in the live API).
2. Imbalance strategies, 5-fold CV, permutation importance + mutual information.
3. Calibration check, robustness to randomly missing features.
4. Test set used once; the final deployable model is saved in the same artifact format as the old one.
Reads data/processed/sellers_split.csv (made by ml/make_splits.py).
"""
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (GradientBoostingClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score, brier_score_loss, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None
try:
    from imblearn.over_sampling import SMOTE
except ImportError:
    SMOTE = None
try:
    from sklearn.frozen import FrozenEstimator
except ImportError:
    FrozenEstimator = None

warnings.filterwarnings("ignore")
SEED = 42
ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs" / "figures"
OUT_MODEL = ROOT / "backend" / "app" / "models" / "seller_model_deployable.joblib"
FIG.mkdir(parents=True, exist_ok=True)
OUT_MODEL.parent.mkdir(parents=True, exist_ok=True)

FULL = ["rating", "positive_rating_pct", "product_count", "review_count", "pct_1star", "pct_2star",
        "pct_3star", "pct_4star", "pct_5star", "price_deviation", "rating_velocity", "account_age_days"]
DEPLOY = [f for f in FULL if f not in ("price_deviation", "rating_velocity")]
FEATSETS = {"full (12)": FULL, "deployable (10)": DEPLOY}

df = pd.read_csv(ROOT / "data" / "processed" / "sellers_split.csv")
tr, va, te = (df[df["split"] == s] for s in ("train", "val", "test"))
y_tr, y_va, y_te = tr["label"].values, va["label"].values, te["label"].values
print(f"train={len(tr)} val={len(va)} test={len(te)}; suspicious share {y_tr.mean():.3f}")


# ----------------------------------------------------------------- helpers
def specs():
    s = {  # name: (estimator, needs_scaling, uses_sample_weight)
        "Majority class": (DummyClassifier(strategy="most_frequent"), False, False),
        "Naive Bayes": (GaussianNB(), False, True),
        "k-NN (k=15)": (KNeighborsClassifier(15), True, False),
        "Logistic Regression": (LogisticRegression(class_weight="balanced", max_iter=2000), True, False),
        "SVM (RBF)": (SVC(class_weight="balanced", random_state=SEED), True, False),
        "Decision Tree": (DecisionTreeClassifier(max_depth=5, min_samples_leaf=10, class_weight="balanced",
                                                 random_state=SEED), False, False),
        "Random Forest": (RandomForestClassifier(n_estimators=300, min_samples_leaf=3, n_jobs=-1,
                                                 class_weight="balanced_subsample", random_state=SEED), False, False),
        "Gradient Boosting": (GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=2,
                                                         min_samples_leaf=10, subsample=0.8,
                                                         random_state=SEED), False, True),
        "Hist Gradient Boosting": (HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=3,
                                                                  random_state=SEED), False, True),
        "MLP (neural net)": (MLPClassifier((64, 32), early_stopping=True, max_iter=300, random_state=SEED),
                             True, False),
    }
    if XGBClassifier is not None:
        s["XGBoost"] = (XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                                      eval_metric="logloss", n_jobs=-1, random_state=SEED), False, True)
    return s


def build(name):
    est, scale, weighted = specs()[name]
    steps = [("imp", SimpleImputer(strategy="median"))] + ([("sc", StandardScaler())] if scale else [])
    return Pipeline(steps + [("clf", est)]), weighted


def resample(X, y, mode):
    rng = np.random.default_rng(SEED)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    if mode == "oversample":
        pos = rng.choice(pos, len(neg), replace=True)
    elif mode == "undersample":
        neg = rng.choice(neg, len(pos), replace=False)
    idx = np.concatenate([pos, neg])
    return X.iloc[idx], y[idx]


def fit(pipe, weighted, X, y, mode=None):
    if mode:
        X, y = resample(X, y, mode)
    if weighted and mode is None:
        pipe.fit(X, y, clf__sample_weight=compute_sample_weight("balanced", y))
    else:
        pipe.fit(X, y)
    return pipe


def score_of(pipe, X):
    return pipe.predict_proba(X)[:, 1] if hasattr(pipe, "predict_proba") else pipe.decision_function(X)


def best_threshold(y, s):
    p, r, t = precision_recall_curve(y, s)
    f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    return float(t[int(np.argmax(f1))]) if len(t) else 0.5


def metrics(y, s, thr):
    pred = (s >= thr).astype(int)
    return {"precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred),
            "f1": f1_score(y, pred), "roc_auc": roc_auc_score(y, s), "pr_auc": average_precision_score(y, s)}


def boot_ci(y, s, fn, n=1000):
    rng, v = np.random.default_rng(SEED), []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            v.append(fn(y[i], s[i]))
    return np.percentile(v, [2.5, 97.5])


# ----------------------------------------------------------------- 1. model comparison
fits, thrs, val_rows, test_rows = {}, {}, [], []
for fs, cols in FEATSETS.items():
    Xtr, Xva, Xte = tr[cols], va[cols], te[cols]
    for name in specs():
        pipe, w = build(name)
        fit(pipe, w, Xtr, y_tr)
        sv = score_of(pipe, Xva)
        thr = 0.5 if name == "Majority class" else best_threshold(y_va, sv)
        fits[(fs, name)], thrs[(fs, name)] = pipe, thr
        val_rows.append({"features": fs, "model": name, **metrics(y_va, sv, thr)})
        test_rows.append({"features": fs, "model": name, **metrics(y_te, score_of(pipe, Xte), thr)})
    # non-AI baseline: best single feature (chosen on TRAIN), threshold on validation
    fa = {f: roc_auc_score(y_tr, tr[f].fillna(tr[f].median())) for f in cols}
    bf = max(fa, key=lambda f: abs(fa[f] - 0.5))
    sign = 1 if fa[bf] >= 0.5 else -1
    f = lambda d: sign * d[bf].fillna(tr[bf].median()).values
    thr = best_threshold(y_va, f(va))
    nm = f"Single-feature rule ({bf})"
    val_rows.append({"features": fs, "model": nm, **metrics(y_va, f(va), thr)})
    test_rows.append({"features": fs, "model": nm, **metrics(y_te, f(te), thr)})

val_t = pd.DataFrame(val_rows).round(3)
test_t = pd.DataFrame(test_rows).round(3)
for fs in FEATSETS:
    print(f"\n1) VALIDATION, {fs} features (threshold = best F1 on validation):")
    print(val_t[val_t["features"] == fs].drop(columns="features").sort_values("pr_auc", ascending=False)
          .to_string(index=False))

# ----------------------------------------------------------------- 2. imbalance strategies (Gradient Boosting)
print("\n2) Imbalance strategies, Gradient Boosting, deployable features (validation):")
rows = []
for label, mode, weighted in [("none", None, False), ("balanced sample weights", None, True),
                              ("random oversampling", "oversample", False),
                              ("random undersampling", "undersample", False)]:
    pipe, _ = build("Gradient Boosting")
    fit(pipe, weighted, tr[DEPLOY], y_tr, mode)
    sv = score_of(pipe, va[DEPLOY])
    rows.append({"strategy": label, **metrics(y_va, sv, best_threshold(y_va, sv))})
if SMOTE is not None:
    from imblearn.pipeline import Pipeline as ImbPipe
    est = specs()["Gradient Boosting"][0]
    p = ImbPipe([("imp", SimpleImputer(strategy="median")), ("smote", SMOTE(random_state=SEED)), ("clf", est)])
    p.fit(tr[DEPLOY], y_tr)
    sv = p.predict_proba(va[DEPLOY])[:, 1]
    rows.append({"strategy": "SMOTE", **metrics(y_va, sv, best_threshold(y_va, sv))})
else:
    print("  (pip install imbalanced-learn to add SMOTE)")
print(pd.DataFrame(rows).round(3).to_string(index=False))

# ----------------------------------------------------------------- choose final models (validation only)
cand = val_t[~val_t["model"].isin(["Majority class"]) & ~val_t["model"].str.startswith("Single")]
best = {fs: cand[cand["features"] == fs].sort_values("pr_auc", ascending=False).iloc[0]["model"] for fs in FEATSETS}
print("\nSelected on validation PR-AUC:", best)

# ----------------------------------------------------------------- 3. TEST (once)
print("\n3) TEST results (evaluated once), threshold fixed from validation:")
print(test_t.sort_values(["features", "pr_auc"], ascending=[True, False]).to_string(index=False))

fs_d = "deployable (10)"
name_d, pipe_d, thr_d = best[fs_d], fits[(fs_d, best[fs_d])], thrs[(fs_d, best[fs_d])]
s_te = score_of(pipe_d, te[DEPLOY])
lo1, hi1 = boot_ci(y_te, s_te, roc_auc_score)
lo2, hi2 = boot_ci(y_te, s_te, average_precision_score)
print(f"\nFinal deployable model: {name_d}, threshold {thr_d:.3f}")
print(f"  test ROC-AUC {roc_auc_score(y_te, s_te):.3f} (95% CI {lo1:.2f}-{hi1:.2f}), "
      f"PR-AUC {average_precision_score(y_te, s_te):.3f} (95% CI {lo2:.2f}-{hi2:.2f})")
ConfusionMatrixDisplay.from_predictions(y_te, (s_te >= thr_d).astype(int),
                                        display_labels=["legitimate", "suspicious"], cmap="Blues")
plt.title(f"{name_d}, deployable features (test)")
plt.tight_layout(); plt.savefig(FIG / "seller_confusion_test.png", dpi=150); plt.close()

# ----------------------------------------------------------------- 4. 5-fold CV (train + validation)
print("\n4) 5-fold stratified CV on train+validation, deployable features (PR-AUC mean +/- std):")
trva = pd.concat([tr, va])
Xa, ya = trva[DEPLOY], trva["label"].values
top3 = cand[cand["features"] == fs_d].sort_values("pr_auc", ascending=False)["model"].head(3).tolist()
for name in top3 + ["Logistic Regression"] * (0 if "Logistic Regression" in top3 else 1):
    sc = []
    for a, b in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xa, ya):
        pp, w = build(name)
        fit(pp, w, Xa.iloc[a], ya[a])
        sc.append(average_precision_score(ya[b], score_of(pp, Xa.iloc[b])))
    print(f"  {name:24s} {np.mean(sc):.3f} +/- {np.std(sc):.3f}")

# ----------------------------------------------------------------- 5. feature importance / selection
print(f"\n5) Feature importance for {name_d} (deployable features):")
pi = permutation_importance(pipe_d, va[DEPLOY], y_va, scoring="average_precision", n_repeats=10,
                            random_state=SEED)
mi = mutual_info_classif(SimpleImputer(strategy="median").fit_transform(tr[DEPLOY]), y_tr, random_state=SEED)
imp = pd.DataFrame({"feature": DEPLOY, "permutation_drop_in_PR_AUC": pi.importances_mean.round(4),
                    "mutual_information": mi.round(4)}).sort_values("permutation_drop_in_PR_AUC", ascending=False)
print(imp.to_string(index=False))

# ----------------------------------------------------------------- 6. calibration
print("\n6) Calibration of the deployed score (test set):")
brier_raw = brier_score_loss(y_te, np.clip(s_te, 0, 1)) if hasattr(pipe_d, "predict_proba") else float("nan")
print(f"  Brier score, uncalibrated: {brier_raw:.4f}  (lower is better; always predicting the base rate = "
      f"{brier_score_loss(y_te, np.full(len(y_te), y_tr.mean())):.4f})")
plt.figure(figsize=(5, 4.5))
plt.plot([0, 1], [0, 1], "k--", lw=0.8)
if hasattr(pipe_d, "predict_proba"):
    fp, mp = calibration_curve(y_te, s_te, n_bins=8, strategy="quantile")
    plt.plot(mp, fp, "o-", label="uncalibrated score")
    if FrozenEstimator is not None:
        cal = CalibratedClassifierCV(FrozenEstimator(pipe_d), method="isotonic").fit(va[DEPLOY], y_va)
        sc_cal = cal.predict_proba(te[DEPLOY])[:, 1]
        print(f"  Brier score, isotonic-calibrated on validation: {brier_score_loss(y_te, sc_cal):.4f}")
        fp, mp = calibration_curve(y_te, sc_cal, n_bins=8, strategy="quantile")
        plt.plot(mp, fp, "s-", label="isotonic calibrated")
plt.xlabel("mean predicted score"); plt.ylabel("observed suspicious share"); plt.legend()
plt.title("Reliability (test)"); plt.tight_layout()
plt.savefig(FIG / "seller_calibration.png", dpi=150); plt.close()

# ----------------------------------------------------------------- 7. robustness to missing features
print("\n7) Test ROC-AUC when a share of feature values is randomly hidden (mean of 5 repeats):")
plt.figure(figsize=(5.5, 4))
for fs, cols in FEATSETS.items():
    pipe = fits[(fs, best[fs])]
    xs, aucs = [0.0, 0.2, 0.4, 0.6], []
    for p in xs:
        vals = []
        for r in range(5):
            rng = np.random.default_rng(SEED + r)
            Xm = te[cols].mask(rng.random(te[cols].shape) < p)
            vals.append(roc_auc_score(y_te, score_of(pipe, Xm)))
        aucs.append(np.mean(vals))
    print(f"  {fs:16s} " + "  ".join(f"{int(p*100)}% hidden: {a:.3f}" for p, a in zip(xs, aucs)))
    plt.plot([p * 100 for p in xs], aucs, "o-", label=f"{fs}: {best[fs]}")
plt.xlabel("% of feature values hidden"); plt.ylabel("test ROC-AUC"); plt.legend(fontsize=7)
plt.tight_layout(); plt.savefig(FIG / "seller_robustness.png", dpi=150); plt.close()

# ----------------------------------------------------------------- save
artifact = {
    "model": pipe_d, "feature_names": DEPLOY, "threshold": float(thr_d), "model_name": name_d,
    "model_version": "2.0-deployable", "target_classes": {0: "legitimate", 1: "suspicious"},
    "reference": {f: np.nanpercentile(tr[f], [5, 25, 50, 75, 95]).round(4).tolist() for f in DEPLOY},
    "training_note": "Synthetic data. Threshold chosen on validation to maximise F1. "
                     "Uses only features the public Daraz page can provide.",
}
joblib.dump(artifact, OUT_MODEL)
val_t.to_csv(ROOT / "docs" / "seller_models_val.csv", index=False)
test_t.to_csv(ROOT / "docs" / "seller_models_test.csv", index=False)
print(f"\nSaved {OUT_MODEL.name} (10 features), tables in docs/, figures in docs/figures/")
