
from pathlib import Path

import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    average_precision_score,
    roc_auc_score,
)

# --------------------------------------------------
# 1. Define paths and load datasets
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

train = pd.read_csv(DATA_DIR / "sellers_train.csv")
val = pd.read_csv(DATA_DIR / "sellers_val.csv")

# --------------------------------------------------
# 2. Separate features and target
# --------------------------------------------------

# Exclude the seller identifier and target label.
X_train = train.drop(columns=["seller_id", "label"])
y_train = train["label"]

X_val = val.drop(columns=["seller_id", "label"])
y_val = val["label"]

# --------------------------------------------------
# 3. Calculate balanced sample weights
# --------------------------------------------------

# Give more importance to suspicious sellers during training.
sample_weights = compute_sample_weight(
    class_weight="balanced",
    y=y_train
)

# --------------------------------------------------
# 4. Build and train Gradient Boosting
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

model.fit(
    X_train,
    y_train,
    classifier__sample_weight=sample_weights
)

# --------------------------------------------------
# 5. Get suspicious-class probabilities
# --------------------------------------------------

# We need probabilities because we will test
# different classification thresholds.
probabilities = model.predict_proba(X_val)[:, 1]

print("\n===== GRADIENT BOOSTING THRESHOLD TUNING =====")

# These ranking metrics do not depend on the threshold.
print("\nROC-AUC:", round(roc_auc_score(y_val, probabilities), 4))
print("PR-AUC:", round(average_precision_score(y_val, probabilities), 4))

# --------------------------------------------------
# 6. Evaluate different thresholds
# --------------------------------------------------

thresholds = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]

print("\nThreshold | Precision | Recall | F1-score | Flagged")
print("-" * 58)

for threshold in thresholds:

    # Convert probabilities into class predictions.
    predictions = (probabilities >= threshold).astype(int)

    # Calculate suspicious-class performance.
    precision = precision_score(
        y_val, predictions, zero_division=0
    )

    recall = recall_score(
        y_val, predictions, zero_division=0
    )

    f1 = f1_score(
        y_val, predictions, zero_division=0
    )

    # Count the number of sellers flagged as suspicious.
    flagged = predictions.sum()

    print(
        f"{threshold:9.1f} | "
        f"{precision:9.4f} | "
        f"{recall:6.4f} | "
        f"{f1:8.4f} | "
        f"{flagged:7d}"
    )

    # Show the confusion matrix for each threshold.
    print("Confusion Matrix:")
    print(confusion_matrix(y_val, predictions))
    print("-" * 58)
