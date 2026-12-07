
from pathlib import Path

import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)

# --------------------------------------------------
# 1. Define paths and load datasets
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

# Training data is used to fit the model.
train = pd.read_csv(DATA_DIR / "sellers_train.csv")

# Test data is reserved for final evaluation.
test = pd.read_csv(DATA_DIR / "sellers_test.csv")

# --------------------------------------------------
# 2. Separate features and target labels
# --------------------------------------------------

# seller_id is an identifier, not a predictive feature.
X_train = train.drop(columns=["seller_id", "label"])
y_train = train["label"]

X_test = test.drop(columns=["seller_id", "label"])
y_test = test["label"]

# --------------------------------------------------
# 3. Calculate class weights
# --------------------------------------------------

# Give the minority suspicious class more influence
# during model training.
sample_weights = compute_sample_weight(
    class_weight="balanced",
    y=y_train
)

# --------------------------------------------------
# 4. Build the selected Gradient Boosting model
# --------------------------------------------------

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),

    ("classifier", GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=2,
        min_samples_leaf=10,
        subsample=0.8,
        random_state=42
    ))
])

# Train using only the training dataset.
model.fit(
    X_train,
    y_train,
    classifier__sample_weight=sample_weights
)

# --------------------------------------------------
# 5. Predict suspicious-class scores
# --------------------------------------------------

# Get the model's score for class 1 (suspicious).
test_scores = model.predict_proba(X_test)[:, 1]

# Use the threshold selected on validation data.
FINAL_THRESHOLD = 0.80

# Convert scores into binary predictions.
test_predictions = (
    test_scores >= FINAL_THRESHOLD
).astype(int)

# --------------------------------------------------
# 6. Evaluate final test performance
# --------------------------------------------------

print("\n===== FINAL SELLER MODEL: TEST RESULTS =====")

print("\nSelected model: Gradient Boosting")
print("Decision threshold:", FINAL_THRESHOLD)

print("\nAccuracy:")
print(round(
    accuracy_score(y_test, test_predictions), 4
))

print("\nClassification Report:")
print(classification_report(
    y_test,
    test_predictions,
    target_names=["Legitimate", "Suspicious"],
    zero_division=0
))

print("Confusion Matrix:")
print(confusion_matrix(y_test, test_predictions))

print("\nSuspicious-class metrics:")
print("Precision:", round(
    precision_score(y_test, test_predictions, zero_division=0), 4
))
print("Recall:", round(
    recall_score(y_test, test_predictions, zero_division=0), 4
))
print("F1-score:", round(
    f1_score(y_test, test_predictions, zero_division=0), 4
))

# These ranking metrics evaluate the scores independently
# of the selected classification threshold.
print("\nROC-AUC:", round(
    roc_auc_score(y_test, test_scores), 4
))
print("PR-AUC:", round(
    average_precision_score(y_test, test_scores), 4
))

print("\nNumber of sellers flagged as suspicious:",
      int(test_predictions.sum()))

print("Total test sellers:", len(test))

