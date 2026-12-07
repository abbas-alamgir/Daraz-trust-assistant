
from pathlib import Path

import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

# Load training and validation data
train = pd.read_csv(DATA_DIR / "sellers_train.csv")
val = pd.read_csv(DATA_DIR / "sellers_val.csv")

# Remove identifiers and separate features from labels
excluded_columns = ["seller_id", "label"]

X_train = train.drop(columns=excluded_columns)
y_train = train["label"]

X_val = val.drop(columns=excluded_columns)
y_val = val["label"]

# Preprocessing + Logistic Regression
model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    ))
])

# Train
model.fit(X_train, y_train)

# Validation predictions
predictions = model.predict(X_val)
probabilities = model.predict_proba(X_val)[:, 1]

# Evaluation
print("\n===== SELLER BASELINE: VALIDATION RESULTS =====")

print("\nClassification Report:")
print(classification_report(
    y_val,
    predictions,
    target_names=["Legitimate", "Suspicious"],
    zero_division=0
))

print("Confusion Matrix:")
print(confusion_matrix(y_val, predictions))

print("ROC-AUC:", round(roc_auc_score(y_val, probabilities), 4))
print("PR-AUC:", round(average_precision_score(y_val, probabilities), 4))
