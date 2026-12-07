
from pathlib import Path

import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

train = pd.read_csv(DATA_DIR / "sellers_train.csv")
val = pd.read_csv(DATA_DIR / "sellers_val.csv")

excluded = ["seller_id", "label"]

X_train = train.drop(columns=excluded)
y_train = train["label"]

X_val = val.drop(columns=excluded)
y_val = val["label"]

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", RandomForestClassifier(
        n_estimators=400,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    ))
])

model.fit(X_train, y_train)

probabilities = model.predict_proba(X_val)[:, 1]

thresholds = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]

results = []

for threshold in thresholds:

    predictions = (probabilities >= threshold).astype(int)

    results.append({
        "threshold": threshold,
        "precision": precision_score(
            y_val, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_val, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_val, predictions, zero_division=0
        ),
        "flagged_sellers": int(predictions.sum())
    })

results_df = pd.DataFrame(results)

print("\n===== RANDOM FOREST THRESHOLD COMPARISON =====")
print(results_df.round(4).to_string(index=False))

for threshold in thresholds:

    predictions = (probabilities >= threshold).astype(int)

    print(f"\nThreshold: {threshold}")
    print(confusion_matrix(y_val, predictions))
