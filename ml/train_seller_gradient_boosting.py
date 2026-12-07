
from pathlib import Path

import pandas as pd

# Preprocessing
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# Gradient Boosting classifier
from sklearn.ensemble import GradientBoostingClassifier

# Calculate weights for imbalanced classes
from sklearn.utils.class_weight import compute_sample_weight

# Evaluation metrics
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
)

# --------------------------------------------------
# 1. Define project paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

# --------------------------------------------------
# 2. Load training and validation datasets
# --------------------------------------------------

train = pd.read_csv(DATA_DIR / "sellers_train.csv")
val = pd.read_csv(DATA_DIR / "sellers_val.csv")

# --------------------------------------------------
# 3. Separate features (X) and target (y)
# --------------------------------------------------

# seller_id is an identifier, not a predictive feature.
# label is what the model is learning to predict.

excluded = ["seller_id", "label"]

X_train = train.drop(columns=excluded)
y_train = train["label"]

X_val = val.drop(columns=excluded)
y_val = val["label"]

# --------------------------------------------------
# 4. Calculate balanced sample weights
# --------------------------------------------------

# Give more importance to the minority class (suspicious).
# Calculate weights using training labels only.

sample_weights = compute_sample_weight(
    class_weight="balanced",
    y=y_train
)

# --------------------------------------------------
# 5. Build the Gradient Boosting pipeline
# --------------------------------------------------

# Median imputation handles missing numerical features.
# Scaling is not required for tree-based models.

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

# --------------------------------------------------
# 6. Train the model
# --------------------------------------------------

# Pass sample weights to the classifier inside the pipeline.

model.fit(
    X_train,
    y_train,
    classifier__sample_weight=sample_weights
)

# --------------------------------------------------
# 7. Generate validation predictions
# --------------------------------------------------

# Default classification threshold is 0.5.

predictions = model.predict(X_val)

# Probability that a seller belongs to suspicious class (1).
probabilities = model.predict_proba(X_val)[:, 1]

# --------------------------------------------------
# 8. Evaluate model performance
# --------------------------------------------------

print("\n===== GRADIENT BOOSTING RESULTS =====")

print("\nClassification Report:")

print(
    classification_report(
        y_val,
        predictions,
        target_names=["Legitimate", "Suspicious"],
        zero_division=0
    )
)

print("\nConfusion Matrix:")

print(confusion_matrix(y_val, predictions))

# ROC-AUC measures how well the model ranks the classes.
print(
    "\nROC-AUC:",
    round(roc_auc_score(y_val, probabilities), 4)
)

# PR-AUC is particularly useful for imbalanced datasets.
print(
    "PR-AUC:",
    round(average_precision_score(y_val, probabilities), 4)
)

# --------------------------------------------------
# 9. Inspect feature importance
# --------------------------------------------------

classifier = model.named_steps["classifier"]

importance = pd.DataFrame({
    "feature": X_train.columns,
    "importance": classifier.feature_importances_
})

importance = importance.sort_values(
    by="importance",
    ascending=False
)

print("\n===== FEATURE IMPORTANCE =====")

print(importance.to_string(index=False))
